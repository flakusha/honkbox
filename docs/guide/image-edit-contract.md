# Image edit v1 contract (`POST /v1/images/edits`)

This document describes the current image-edit surface as implemented. It is a contract-honesty doc only (no wire change).

## Route

- `POST /v1/images/edits` (multipart form), handler `post_images_edits` in `crates/server/src/routes/images_edit.rs`.
- Registered in `crates/server/src/routes.rs` (OpenAPI path/operation lives with route registration).

## Supported modes (v1)

| Mode | How to request it | Notes | Evidence |
|---|---|---|---|
| img2img | Provide `image` + `prompt`; omit `mask`. | Denoise strength is `strength` in `(0, 1]`; default is `honkbox_sd_core::IMG2IMG_STRENGTH`. Output size defaults to source image dimensions when `size` is omitted. | `images_edit.rs`: `ImageEditUpload`, `strength` default, `size` default from PNG dimensions |
| Inpaint | Provide `image` + `mask` + `prompt`. | `mask` is optional in the form but required for inpaint mode; when present it must be PNG bytes with a parseable IHDR. | `images_edit.rs`: `mask` field, `require_png_bytes()`; generation uses mask for inpaint path |

There is no explicit `operation` field. Mode is implied by whether `mask` is present.

## Request fields (multipart)

| Field | Required | Contract | Evidence |
|---|---|---|---|
| `image` | yes | Source image bytes; must be PNG-identifiable and contain parseable IHDR dimensions. Declared content type is carried with the part. | `ImageEditUpload::image`; PNG sniff/IHDR check in handler |
| `mask` | no | Inpaint mask PNG; when provided, validated as PNG bytes with IHDR (`require_png_bytes`). | `ImageEditUpload::mask`, `require_png_bytes()` |
| `prompt` | yes | Render prompt text. | `ImageEditUpload::prompt` |
| `model` | no | SD model alias or catalog slug; resolved like generations. | `resolve_sd_model()` via `images_recipe.rs` |
| `strength` | no | img2img denoise strength `(0, 1]`; default vendor SD default. | `strength` parse/validation |
| `size` | no | `WxH`; default = source image dimensions. | `size` handling / PNG dimensions |
| `recipe` | no | Recipe override name; validated like generations (recipe + explicit field overrides; explicit fields win). | `images_recipe.rs` / `validate_recipe()` |
| `sampler`, `scheduler`, `cfg_scale`, `negative_prompt`, `seed`, `steps` | no | Same validation semantics as image generations. | shared helpers in `images_generate.rs` / `images_inputs.rs` |
| `output_format` | no | `png` (default) / `jpeg` / `webp`; validated. | `parse_output_format()` |
| `output_compression` | no | JPEG quality `[0,100]`; rejected (not clamped) when invalid/out of range. | raw string parse in handler; `images_inputs.rs` semantics |
| `loras` | no | JSON array of `ImagesLora` (same shape/validation as txt2img); max 2, strength `[-2,2]`. | `resolve_loras()` |
| `vae`, `clip` | no | Optional standalone component slugs; sd-cpp only. | `resolve_vae_clip()`; `features.vae_clip` |
| `submission_id` / delivery fields | no | Same delivery/artifact conventions as generations where supported (`DeliveryMode`/artifact path). | `images_inputs.rs`, `images_generate.rs` bundle helpers |

For exact field names/types/status codes, use OpenAPI (`GET /v1/openapi.json`, `crates/server/src/routes.rs` registration).

## Response

- Success returns `ImagesGenerationResponse` (same response shape as generations), with inline base64 or artifact delivery depending on delivery mode.
- Image bytes are encoded per requested `output_format`; artifact/bundle helpers are shared with generation.

Evidence: `images_edit.rs` imports/uses `ImagesGenerationResponse`, `ImageArtifact`, `ImageB64`, shared generation bundle helpers.

## Explicit unsupported (v1)

Not supported by this route/contract (no dedicated wire field, no silent fallback):

- Outpaint / canvas expansion.
- Object removal / magic erase as a named operation.
- Multi-image reference editing / composition.
- Instruction-edit-only mode (text-only edit without source image semantics beyond img2img/inpaint fields).
- Arbitrary non-PNG mask/container contracts beyond the validated PNG path described above.
- `hires_fix` (edits note no hires_fix; hires fix is generation-only).

Clients should not send unsupported operation names; there is no `operation` enum on this route. Feature-detect related capabilities via `GET /v1/capabilities` (`features.lora`, `features.vae_clip`, `features.controlnet` is generation-side, `formats`).

## Errors / limits (key)

| Condition | Behavior | Evidence |
|---|---|---|
| Bad multipart/body parse | 400 OpenAI-style error (`bad_multipart` / `openai_error_response`). | `bad_edit_multipart()` |
| Missing/invalid `image` or missing `prompt` | 400 named validation error. | handler validation |
| Image/mask not PNG or missing IHDR | 400; message names sniffed format/detail, never extension. | `require_png_bytes()`, `png_dimensions()` |
| Invalid `strength` / `size` / `output_format` / `output_compression` / `steps` / `loras` / `vae` / `clip` | 400 named validation errors (reject, not clamp, for ranges like compression). | shared validators in `images_inputs.rs`, `images_generate.rs` |
| Unknown model/recipe/control component | 400/404-class mapped route errors per resolver. | `resolve_sd_model()`, `resolve_loras()`, `resolve_vae_clip()` |
| Admission pressure | 429 with `Retry-After` per admission policy. | `admit_then_register()` / queue contract |
| License refusal | Policy refusal mapped by generation helpers. | `LicenseRefusal` handling |
| Backend/runtime generation failure | Mapped generation failure response. | `GenerationFailure` / `generate_image_pair_typed()` |

Size/body ceilings are router/capability driven (`formats.limits.body_bytes`, route body limits); do not assume a client-side-only limit.

## Related

- Generations: `POST /v1/images/generations` (`crates/server/src/routes/images_generate.rs`).
- Capability flags: `docs/guide/capabilities-matrix.md`.
- Backend/image-format notes: `docs/guide/media-capabilities.md`.
