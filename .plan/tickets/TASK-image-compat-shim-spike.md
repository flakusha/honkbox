# TASK: sd.cpp/sdapi image-compat shim spike

<!-- markdownlint-disable MD013 -->

Status: done (2026-12-06; decision section in this file)
Priority: P3
Epic: epic-sd-native-backend
Owner: compat-decisions-lane
Acceptance: a recorded decision on whether honkbox serves an sd.cpp-compatible subset (`/sdapi/v1/txt2img|img2img` sync, `/sdcpp/v1/capabilities`, job polling) backed by `SdPipeline`, and what stays honkbox-native if not.
Verification: documentation decision review; `bun run codegen:check` if a DTO is sketched
Links: stable-diffusion.cpp `examples/server/api.md` (three families: native `/sdcpp/v1` jobs, sync `/sdapi/v1`, OpenAI `/v1/images`); loop-lore `src/generation/image-engine/{sdapi,sdcpp,openai}.ts` (consumers per family); `TASK-loop-lore-provider-smoke` (already covers `/v1/images/generations` interop)
Resources: none (spike; no model downloads)

## Change

- Assess which family maps cleanly: `/v1/images/generations|edits` already exists (smoke-covered); the gap is the sync `/sdapi/v1` pair (response-on-finish + `/sdapi/v1/progress`, `denoising_strength` clamp, hr-fix fields) and native `/sdcpp/v1` job polling (`queued|generating|completed|failed|cancelled`, `completed-ttl` pruning, `409 model_busy` on load).
- Assess `<lora:…>` prompt tags (explicitly unsupported by sd.cpp — structured `lora` fields instead) against honkbox's LoRA path, and the `503 model_not_loaded`/`model_loading` states against the residency ledger.
- Non-goal: video (`/sdcpp/v1/vid_gen`, `/v1/video`) and upscale — separate epics own those.

## Acceptance detail

Spike concludes shim-a-family, shim-nothing (document why), or extend-`/v1/images` instead; a follow-up ticket is filed only for the chosen path. No route code in this ticket.

- [x] The spike states one of the three conclusions with its reason.
- [x] A follow-up ticket is filed only for the chosen path (none: the chosen path needs no implementation).
- [x] No route code in this ticket.

## Decision (2026-12-06)

Verdict: **shim-nothing** for `/sdapi/v1/*` and `/sdcpp/v1/*`; the OpenAI
family (`/v1/images/generations`, `/v1/images/edits`) stays the one image API.
No follow-up ticket is filed: the extensions the sd.cpp families carry are
already reachable through `/v1/images`.

### Assessment (master `4de2bc53`, read, not executed)

- `/v1/images/generations` already covers the sync pair: `hires_fix`,
  reject-not-clamp strength fields, per-request `loras`, `seed`, batch and
  grid sweeps (`crates/api-types/src/api/images.rs`,
  `ImagesGenerationRequest`), under the same job registry and GPU lease as
  every other route (`crates/server/src/routes/images_generate.rs`).
- `/sdapi/v1/txt2img|img2img` reaches no API handler: `/sdapi` is not an API
  root in `is_ui_path` (`crates/server/src/salvo_app.rs:13-19`), so the path
  falls through to the static UI fallback; the compat matrix lists it as a
  rejected shim (`crates/server/tests/fixtures/compat/images-native.json`).
- `/sdcpp/v1` job polling would duplicate `/v1/jobs` and `/v1/events` with a
  second state vocabulary (`queued|generating|completed|failed|cancelled`,
  `completed-ttl` pruning) over one registry.
- `<lora:…>` prompt tags: sd.cpp does not support them either; honkbox takes
  adapters only as the structured `loras` field, and a tag left in the prompt
  is plain prompt text. Nothing to translate.
- `503 model_not_loaded` / `model_loading` map onto the residency ledger, which
  answers a busy slot as 429 and a never-fitting demand as 503
  (`crates/server/src/admission.rs`); a second status vocabulary for the same
  ledger would be a contract fork.

### What stays honkbox-native

Inline `b64_json` delivery, artifact delivery via `X-Honkbox-Delivery`,
grid sweeps, the job and event envelopes, and the `OpenAiError` error family.

### Why not a shim

Two families over one `SdPipeline` means two request validators, two status
vocabularies and two polling surfaces to keep honest, for consumers that
already have the OpenAI shape (`TASK-loop-lore-provider-smoke` covers
`/v1/images/generations`). Revisit only with a named consumer that cannot
switch family.

## Non-goals of the decision

- No `/sdapi/v1` or `/sdcpp/v1` route, DTO, capability flag or fixture.
- No change to `/v1/images/generations|edits`.
- Video and upscale stay with their own epics.
