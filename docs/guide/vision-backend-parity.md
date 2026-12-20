# Vision / backend parity matrix (code-grounded)

This matrix describes how vision (image input to chat) is advertised and enforced today. No runtime behavior change.

## Sources

- Capability derivation: `crates/server/src/routes/capabilities.rs` (`vision_built()`, `ash_llm_serves_chat()`, `managed_llama_serves()`, `capabilities_document()`).
- Vision request gate: `crates/server/src/routes/chat_prep.rs` (`vision_unsupported_message()`, chat pipeline checks).
- Vision OCR/capability probe: `crates/server/src/routes/vlm_ocr.rs` (`available()`, `ocr_capability()`).
- DTOs: `crates/api-types/src/api/capabilities.rs` (`VisionFeature`, `FeatureFlags`).
- Media/operator notes: `docs/guide/media-capabilities.md`.

## Vision parity

| Backend / path | Image input (chat vision) | `features.vision.built` contribution | Model/catalog precondition | Evidence |
|---|---|---|---|---|
| In-process llama.cpp (non-Ash, non-managed) | Supported when compiled with vision and a real mmproj/projector is available for the selected model. | `true` when `llm-vision` is compiled and path is not Ash and not managed (`vision_built(compiled, ash=false, managed=false, mmproj=_ )`). | Catalog entry must advertise `capabilities.vision` (sibling `mmproj*.gguf` discovery / operator override rules as implemented). Request on non-vision model returns named 400 `vision_unsupported`. | `routes/capabilities.rs::vision_built`; `routes/chat_prep.rs` vision gate; `docs/guide/media-capabilities.md` |
| Managed llama-server (`llama-server-managed`) | Supported only when managed child has a resolved mmproj. | `true` only when managed and `mmproj` resolved (`vision_built(... managed=true, mmproj=true)`). | Same vision-capable model/catalog requirement at request time; managed startup must resolve mmproj. | `routes/capabilities.rs::vision_built`, `managed_llama_serves()`; capabilities `llama_prompt_cache`/managed notes |
| Ash LLM (`ash-llm`) | **Not advertised / not supported as vision chat path.** | No in-process vision contribution when Ash serves chat; Ash path is excluded. | N/A (no vision). | `routes/capabilities.rs`: `vision_built` excludes Ash; `ash_llm_serves_chat()`; `vlm_ocr::available()` returns false when Ash serves chat |
| Stub / attached non-llama.cpp (no mtmd vision path) | Not a vision-serving llama.cpp path. | No llama.cpp vision claim from this path. | N/A. | `routes/capabilities.rs` llama/managed predicates; `vision_built` |

## Capability fields to check

`GET /v1/capabilities` reports:

- `features.vision.built`: build/runtime path can serve vision under its preconditions.
- `features.vision.models`: count of live catalog entries currently advertising `capabilities.vision`.
- `features.vision.remote_urls`: whether remote `http(s)` image URLs are fetched for chat image parts (`[vision] remote_image_urls`); default off (`data:`-only). Fetching additionally requires a non-empty `remote_image_allowlist`: only hosts matching an exact-hostname or IP/CIDR entry are fetched, invalid allowlist entries are ignored fail-closed, and with an empty allowlist every remote URL is refused with `image_url_host_not_allowed` (`config/vision.rs` `VisionConfig`; `routes/remote_images.rs::fetch_remote_images`). Vision gate still applies before fetch.

Evidence: `api-types/src/api/capabilities.rs` `VisionFeature`; `routes/capabilities.rs` builder.

## Request/response honesty

| Case | Behavior | Evidence |
|---|---|---|
| Image part on model/path without vision | Named 400 `vision_unsupported` (`vision_unsupported_message` names the model). | `routes/chat_prep.rs` |
| VLM OCR engine (`vlm-mtmd`) selected but unavailable | 501 `recognition_engine_unsupported` / capability says unavailable. | `routes/recognition.rs`; `routes/vlm_ocr.rs::available()` |
| Ash LLM backend active | No vision advertisement; VLM OCR availability false when Ash serves chat. | `routes/capabilities.rs`, `routes/vlm_ocr.rs` |
| Managed llama-server without mmproj | Vision not built/advertised by managed predicate. | `routes/capabilities.rs::vision_built()` |

## Non-goals

- This doc does not propose Ash inference work.
- No claim of audio-input multimodal support through chat vision; audio has separate `/v1/audio/*` routes (see `media-capabilities.md`).
