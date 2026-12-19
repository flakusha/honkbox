# Capabilities matrix (code-grounded)

Source of truth: `GET /v1/capabilities` builds `Capabilities` at request time from compiled features, runtime config, and the live catalog (`crates/server/src/routes/capabilities.rs`, `capabilities_document`). DTO shape and field meanings are defined in `crates/api-types/src/api/capabilities.rs` (re-exported by `crates/api-types/src/lib.rs`). This page is a hand-authored matrix grounded in those types; it is **not** auto-generated. For the full wire schema, use `GET /v1/openapi.json` / `packages/web-ui/src/gen/openapi.json`.

## Top-level `Capabilities` fields

| Field | Type / meaning | Route / surface | Requires (model/tool/build/config) | Evidence |
|---|---|---|---|---|
| `api_version` | Wire-contract version (`"v1"`), independent of crate release version. | `GET /v1/capabilities` | None (constant). | `api-types/src/api/capabilities.rs` (`API_VERSION`, version policy) |
| `server` | `ServerInfo { name, version }`. | Identity only. | Build metadata (`CARGO_PKG_VERSION`). | `api-types/src/api/capabilities.rs` `ServerInfo` |
| `features` | Feature flags derived at request time. | See feature table below. | Varies per flag. | `api-types/src/api/capabilities.rs` `FeatureFlags`; builder in `routes/capabilities.rs` |
| `formats` | Ingest/output containers + limits. | Image ingest/output and body ceiling advertisement. | Compiled format registry/encoders. | `api-types/src/api/capabilities.rs` `Formats`; `formats_capability()` in `routes/capabilities.rs` |
| `auth` | Auth mode in effect (`none`/`bearer`/`jwt`/`both`); key value never exposed. | All routed requests (middleware). | Server auth config + env key/JWT config. | `api-types/src/api/capabilities.rs` `AuthCapabilities`; auth derivation in `routes/capabilities.rs` |
| `queue` | Admission knobs (`gpu_slots`, `queue_wait_secs`, `retry_after_secs`, per-kind queue caps/ttl/reserved). | 429/retry planning; admission-gated routes. | Runtime ledger/admission config. | `api-types/src/api/capabilities.rs` `QueueCapabilities`; `routes/capabilities.rs` queue block |
| `image_ops` | CPU image-ops op vocabulary + matting sidecar liveness. | `POST /v1/image-ops` (ops list); matting depends on sidecar. | Route always compiled; matting available only when sidecar URL resolves. | `api-types/src/api/capabilities.rs` `ImageOpsCapability`; `routes/capabilities.rs` |
| `llama_prompt_cache` | Managed llama-server prompt-cache status. | Managed llama-server chat path. | Present only after app started and prompt-cache flag detected. | `api-types/src/api/capabilities.rs` field; `routes/apps.rs` cache status |
| `tools` | Chat tool-calling fidelity (`tool_choice`/`parallel_tool_calls` contract note). | `POST /v1/chat/completions` (+ chat routes). | Omitted when Ash LLM serves chat. | `api-types/src/api/capabilities.rs` `ToolCallingCapability`; `routes/capabilities.rs` |
| `recognition` | Per-kind recognition availability + OCR engine metadata. | `POST /v1/recognize`, OCR routes. | Compiled backend/weights/config; OCR also probes VLM/local engine availability. | `api-types/src/api/capabilities.rs` `RecognitionFeature`; `routes/recognition.rs`, `routes/vlm_ocr.rs` |
| `external_tools` | Discovered external engines (version/capability/availability reason). | `GET /v1/external-tools` and tool-backed routes. | External binaries installed/discoverable. | `api-types/src/api/capabilities.rs` `ExternalToolsCapability`; `routes/external_tools.rs` |
| `storage` | Local data-dir presence for artifact delivery. | Artifact delivery / job bundles. | Configured writable data dir. | `api-types/src/api/capabilities.rs` `StorageCapability` |
| `texture_postprocess` | `oiiotool`/`maketx` texture postprocess availability. | Texture postprocess surface. | External texture tools present. | `api-types/src/api/capabilities.rs` `TexturePostprocessCapability`; `routes/capabilities.rs` |
| `nsfw` | NSFW policy/model/threshold. | NSFW-gated image flows. | Runtime NSFW config/model. | `api-types/src/api/capabilities.rs` `NsfwCapability`; `runtime_config::nsfw_facts()` |
| `mesh` | External mesh upstreams/models/freshness. | Mesh external surface. | Mesh runtime config/discovery. | `api-types/src/api/capabilities.rs` `MeshExternalCapability`; `mesh_discovery.rs` |
| `signed_urls` | Signed URL delivery enablement + TTL. | Artifact/content signed URL delivery. | Runtime signed URL config. | `api-types/src/api/capabilities.rs` `SignedUrlCapability` |
| `scopes` | Scoped-credential enablement + scope names. | Auth scope enforcement. | Scope config. | `api-types/src/api/capabilities.rs` `ScopeCapability` |
| `licenses` | Curated model/asset license records. | Model/license inspection. | Curated catalog license records. | `api-types/src/api/capabilities.rs` `LicenseCapability`; `catalog::licenses::records()` |
| `blender_limits` | Enforced Blender job bounds. | `POST /v1/jobs/blender`. | Blender job route constants. | `api-types/src/api/capabilities.rs` `BlenderLimitsCapability`; `routes/blender.rs` |
| `openscad_limits` | Enforced OpenSCAD job bounds. | `POST /v1/jobs/openscad`. | OpenSCAD job route constants. | `api-types/src/api/capabilities.rs` `OpenScadLimitsCapability`; `routes/openscad.rs` |
| `command_blocks` | Registered command-block ids (catalog-derived, not runtime availability). | `POST /v1/commands` / command planning. | Server-owned command-block registry. | `api-types/src/api/capabilities.rs` `CommandBlocksCapability`; `command_blocks.rs` |
| `tokenize` | Tokenize route advertisement. | `POST /v1/tokenize`. | Enabled for stub-llm or llama-cpp backends (not Ash/attached tokenizer-less backends). | `api-types/src/api/capabilities.rs` `TokenizeCapability`; `routes/capabilities.rs` |
| `cancel_checkpoints` | Per-job-kind cancel checkpoint taxonomy. | Job cancellation behavior. | Job-kind registry. | `api-types/src/api/capabilities.rs` `CancelCheckpointsCapability`; `jobs_registry` |
| `determinism` | Reproducibility profiles per active backend. | Reproducibility claims. | Active backend/runtime. | `api-types/src/api/capabilities.rs` `DeterminismCapability`; `jobs/determinism.rs` |
| `openapi` | OpenAPI document location (`/v1/openapi.json`). | API schema discovery. | None. | `routes/capabilities.rs` |
| `models` | Model catalog location (`/v1/models`). | Model discovery. | None. | `routes/capabilities.rs` |
| `provenance` | Offline model provenance vocab/schema versions. | Model provenance/capability contract. | Registry provenance constants. | `api-types/src/api/capabilities.rs` `CapabilitiesProvenance` |
| `model_catalog_search` | Remote model-catalog search providers. | `GET /v1/model-catalog/search`. | Implemented search providers. | `api-types/src/api/capabilities.rs` via `model_catalog_search` type; `routes/model_catalog_search.rs` |
| `downloads` | Per-provider download integrity/resume/rate-limit facts. | `/v1/downloads*`. | Download provider implementation. | `api-types/src/api/capabilities.rs` `DownloadCapability`; `routes/downloads.rs` |

## `features` flags (from `FeatureFlags`)

| Feature flag | Route / surface | Requires (build/tool/model/config) | Honest absence / note | Evidence |
|---|---|---|---|---|
| `vision` (`VisionFeature { built, models, remote_urls }`) | Chat image parts on `/v1/chat`, `/v1/chat/stream`, `/v1/chat/completions`. | `built`: `llm-vision` mtmd path and non-Ash/non-managed in-process path, OR managed llama-server with resolved mmproj. `models`: live catalog entries advertising `capabilities.vision`. `remote_urls`: `[vision] remote_image_urls` opt-in. | Text-only/unsupported vision returns named `vision_unsupported` (400) on chat routes; Ash LLM advertises no vision. | `api-types/src/api/capabilities.rs` `VisionFeature`; `routes/capabilities.rs` (`vision_built`, `vision_models`, `remote_urls: crate::config::vision().remote_image_urls`); `routes/chat_prep.rs` |
| `controlnet` | `POST /v1/images/generations` (`controlnet`, `control_image`, `controlnet_strength`). | SD pipeline that applies control images (sd-cpp path) AND at least one `controlnet`-kind catalog entry. | Valid pair gets named 501 (`controlnet_unsupported`) when unavailable; flag stays false. | `api-types/src/api/capabilities.rs` `ControlNetFeature`; `routes/capabilities.rs`; `routes/images_generate.rs` |
| `lora` | `/v1/images/generations`, `/v1/images/edits` `loras[]`. | SD pipeline support. | Request validation/resolution errors are named; unsupported pipeline behavior is explicit. | `api-types/src/api/capabilities.rs`; `routes/images_inputs.rs` |
| `vae_clip` | `/v1/images/generations`, `/v1/images/edits` `vae`/`clip`. | sd-cpp backend only (`config.sd.backend_id()` equals `SD_CPP_BACKEND_ID` — `sd-cpp-vulkan` with the `vulkan` feature, `sd-cpp-cpu` without). | Valid slugs get named 501 (`vae_clip_unsupported`) when unavailable. | `routes/capabilities.rs` (`vae_clip: sd_facts.sd_cpp_fallback`; `sd_cpp_fallback: backend_id == honkbox_sd_core::SD_CPP_BACKEND_ID`); `sd-core/src/lib.rs` `SD_CPP_BACKEND_ID` |
| `video` | No native `/v1/video*` route. | None (always false). | Always `false`; clients must not probe for native video routes. | `api-types/src/api/capabilities.rs` comment; `routes/capabilities.rs` |
| `decisions` | `POST /v1/systemone` (typed choice/score/noul decisions, zero generated text). | `stub-llm` backend and no swap manager (`systemone_serves_stub`). | `true` only when the stub pipeline serves decisions with no swap manager; other deployments return named 501 (`decision_unsupported`), malformed requests named 400 (`systemone_invalid_request`). | `api-types/src/api/capabilities.rs` `FeatureFlags.decisions`; `routes/capabilities.rs` (`decisions`); `routes/systemone.rs` `systemone_serves_stub`; `salvo_routes/specials.rs` (`v1/systemone`) |
| `audio_cpp` | STT/TTS/diarize audio.cpp families. | `audio-cpp` compile features/families. | `built:false` and empty lists when not compiled; TTS families currently empty. | `api-types/src/api/capabilities.rs` `AudioCppCapabilities`; `routes/capabilities.rs` |
| `jobs` | `GET /v1/jobs`, cancel/delete/job routes. | Job registry/routes mounted. | Reported by capability document. | `api-types/src/api/capabilities.rs`; `routes/capabilities.rs` |
| `events` | `GET /v1/events` SSE. | Events route mounted. | Realtime carriers also reported in `features.realtime`. | `api-types/src/api/capabilities.rs`; `routes/capabilities.rs` |
| `realtime` | `/v1/events`, chat stream, chat WebSocket. | Transport support compiled/mounted. | Transport-level availability is explicit. | `api-types/src/api/capabilities.rs` `RealtimeTransport` |
| `moe_cache` | LLM MoE expert-cache behavior. | Build feature `llm-moe-cache` AND configured `[llm] moe_cache_*` knob. | False when uncompiled or unconfigured. | `routes/capabilities.rs` `moe_cache_feature()` |
| `kv_quant` | Chat request KV cache quant types. | Real llama.cpp chat pipeline for widened types; `f16` always present. | Unknown type outside advertised list is named 400 (`capability_unavailable`). | `routes/capabilities.rs` `kv_quant_types()` |
| `spec_decoding` | Speculative decoding request surface. | `llm-spec-decode` compile + `[llm.spec_decode]` config + llama.cpp chat backend. | `enabled/max_draft/modes` are honest; unsupported requests return named 400. | `routes/capabilities.rs` `spec_decode_modes()` |
| `vad` | VAD in audio worker. | Server compile feature `audio-vad` (forwards to `honkbox-audio-worker/vad`); in `release`, not `default`. | Boolean compile fact (`VAD_COMPILED`). | `routes/capabilities.rs` (`vad: VAD_COMPILED`); `Cargo.toml` `audio-vad`; `audio-worker/src/lib.rs` `VAD_COMPILED` |
| `experimental_ash_sd` | Ash SD backend compile fact. | Compile feature `ash-sd`. | Experimental; separate from sd.cpp fallback fact. | `routes/capabilities.rs` `sd_backend_facts()` |
| `blender` | `POST /v1/jobs/blender`. | Blender engine installed/probed. | Route returns named 501 when unavailable. | `routes/capabilities.rs`; `routes/blender.rs` |
| `openscad` | `POST /v1/jobs/openscad`. | Compatible OpenSCAD engine installed/probed. | Route returns named 501 when unavailable. | `routes/capabilities.rs`; `routes/openscad.rs` |
| `artifact_delivery` | Artifact delivery routes/store. | Resolved data dir (`data_dir.is_some()`). | False means artifact mode unavailable. | `routes/capabilities.rs` |
| `rerank` | `POST /v1/rerank`, `/v1/rerank/`. | Rerank sidecar/model configured (`python_allowlist`/ranker path). | 501 when no ranker configured/available. | `routes/capabilities.rs`; `routes/rerank.rs` |
| `rag` | `/v1/rag*`. | Routes mounted. | Stub-labeled answers until real seams replace stubs (per field comment). | `api-types/src/api/capabilities.rs` |
| `python_sidecar` | Python sidecar-backed routes. | Python sidecar available. | Route-specific 501/5xx when unavailable. | `routes/capabilities.rs` |
| `fizgig` | `POST /v1/fizgig/train`. | Backend enabled and pinned CLI passed startup probe. | Named 501 when unavailable. | `routes/capabilities.rs`; `routes/fizgig.rs` |
| `texture_postprocess` | Texture conversion passes. | `oiiotool`/`maketx` present. | Capability block gives detail. | `routes/capabilities.rs`; `texture_postprocess` |
| `residency_control` | `GET /running`, `POST /api/models/unload`, `POST /api/models/unload/{model}`, `POST /v1/models/{slug}/unload`. | Swap manager installed. | False when no swap manager. | `routes/capabilities.rs` (`residency_control`); `salvo_routes/models_runtime.rs` (`router`); `routes/runtime.rs`; `routes/models.rs` `post_model_unload` |

## Notes

- Capability rows are additive/derived; clients should feature-detect by presence/value, not by crate version.
- `admitting_route()` in `routes/capabilities.rs` maps admission kinds to admitting routes; kinds without an admitting route are advertised as reserved queue capacity.
- For image edit/generation, recognition, OCR, rerank, and audio route contracts, see the companion docs: `image-edit-contract.md`, `vision-backend-parity.md`, `recognition-rerank-audio-contract.md`.
