# TASK: map HTTP error envelopes per route family

<!-- markdownlint-disable MD013 -->

Status: in-progress
Priority: P2
Epic: epic-capabilities-contract
Owner: compat-decisions-lane
Acceptance: `docs/guide/api-error-envelopes.md` documents, and a local compat fixture pins, which envelope, `error.type`, `error.code`, and named 4xx/409/501 contracts each route family returns today; the ticket is descriptive only and changes no wire shape, status code, or error mapping.
Verification: `bunx markdownlint-cli2 docs/guide/api-error-envelopes.md`; `cargo test --locked -p honkbox-server --test compat_matrix` (or a dedicated `error_contract` fixture target added by this ticket); `bun run check`.
Links: `.tmp/research/honkbox-uncovered-questions-next-research-2026-12-05.md:68`; `.tmp/research/api-endpoints-inventory-2026-12-05.md:154-168`; `.tmp/research/honkbox-gap-tickets-review-2026-12-05.md:59`; `TASK-openai-compat-quirk-contracts.md` (pins only the TTS row); `TASK-realtime-envelope-contract.md` (SSE/WS event envelopes only).
Resources: doc + local fixture/stub workers; no model/GPU/network, no live provider.

## Change

- Define the shared envelope semantics from code: `OpenAiErrorDetail` carries `message`, status-derived `type`, optional `param` and `code` (`crates/api-types/src/api/chat_openai.rs:455-495`); `openai_error_response` / `openai_error_param_response` are the OpenAI-body constructors (`crates/server/src/routes/openai_constraints.rs:26-45`). Record the derivation (`400|404 → invalid_request_error`, `429 → rate_limit_error`, other → `server_error`) and that native routes keep plain-text or named errors instead.
- Add one row per route family, with observed status, body shape, `type`, `code` (or "none"), `param`, and the code anchor: OpenAI chat/stream and embeddings (`openai_chat.rs:117-143`, `openai_constraints.rs:26-45`); images generations/edits; audio transcriptions/translations/speech (`audio_transcriptions.rs:220-249`, `audio_speech.rs:34-51`); native chat; image-ops; mesh reroute (`routes/mesh.rs:153-160`: 400/409/502); ComfyUI/apps jobs (`routes/apps.rs:329-350`: 400/501); recognition/OCR; downloads and content URLs (`routes/content_urls.rs:69-90`: named codes `invalid_job_content_name`, `signed_urls_disabled`, `signed_url_unavailable`); jobs/artifacts; and the long-running job families (blender/openscad/commands/fizgig).
- Add representative fixture assertions for rows that are easy to misread: unsupported TTS format is 400 `invalid_request_error` with `code = None` (`audio_speech.rs:43-51`); mesh conflict/unavailable are 409/502; signed-URL disabled is 503 `signed_urls_disabled`; unknown model is 404 with `invalid_request_error`; admission contention is 429 `rate_limit_error` with no new code invention. Pin at least one named non-OpenAI error body to show the two families are distinct.
- State explicitly where an envelope is owned by the handler (raw-byte/JSON parsing routes) and where a named refusal has no `error.code`. Do not normalize the two families or add a new "unified" code.

## Acceptance criteria

- [x] The table covers every route family listed above; each row names status, body shape, `error.type`, `error.code` (or "none"), `param` when present, and a code anchor.
- [x] The doc states the status→`error.type` derivation and that native/custom routes keep their named plain-text envelopes.
- [ ] Fixtures pin the five representative rows and assert "no code" where today's handler returns `None`; no assertion invents a code or status.
- [x] No route, DTO, OpenAPI, status-code, or error-mapping change; no new envelope type.
- [x] No overlap with `TASK-realtime-envelope-contract.md` (SSE/WS/event frames) or with the single TTS row already pinned by `TASK-openai-compat-quirk-contracts.md`.

## Caveats

- This is a truth map, not a harmonization ticket: a surprising row (e.g. 400 with no code) is documented and pinned, not "fixed".
- Several handlers parse raw bytes and own their envelope; an alias row must name the actual constructor rather than assume `OpenAiError::new`.
- Keep fixtures local and stub-driven; no GPU lease or model download.

## Non-goals

- No error normalization, no new `error.code`, no new status code, no capability flag.
- No SSE/WS event-envelope work, no artifact-delivery uniformity work, no audio-translation field fixtures (`TASK-audio-translations-route-contract.md`).
- No exhaustive per-endpoint fixture for all rows — representative pinned rows plus a documented table.

## Outcome

- `docs/guide/api-error-envelopes.md` (new) plus a row in the
  `docs/README.md` table: the status to `error.type` derivation, both
  families, fourteen route-family rows, the handler-owned constructors
  and the pinned rows.
- Pins: `crates/server/tests/compat_matrix/error_contract.rs`, a module of
  the one `compat_matrix` test binary (test
  `representative_rows_keep_their_envelopes`), over
  `crates/server/tests/fixtures/compat/error-envelope.json`: speech bad
  format 400 with `code` and `param` null, mesh disabled 502
  `mesh_disabled`, content URL disabled 503 `signed_urls_disabled`,
  unknown chat model 404 `model_not_found`, slot contention 429
  `gpu_slot_busy` (the case holds the GPU slot), native chat 400 as plain
  text.
- No route, DTO, status code or error mapping changed. The one TTS row
  asserts only the envelope; the request-shape quirks ticket owns the
  format contract.

| Gate | Command | Result |
| --- | --- | --- |
| rustfmt | `cargo fmt --all -- --check` | PASS, exit 0 |
| JSON format | `bunx dprint check crates/server/tests/fixtures/compat/` | PASS, exit 0 |
| markdown | `bunx markdownlint-cli2` on this file and the guide page | PASS, 0 issues |
| docs links | `bun run docs:check` | PASS, 15 files |
| plan links | `giwt plan check-links` | PASS, 522 files |
| file size | `bun run size` | PASS, exit 0 (pre-existing overages only) |
| padding | `bun run lint:padding` | PASS, 0 sites |
| server tests | `cargo test --locked -p honkbox-server --test compat_matrix` | SKIPPED-shared-target-dir-unstable - gate cancelled by the 2026-12-06 policy update; the attempt in flight: the single end-of-lane attempt (2026-12-06 11:23:43-11:24:03) exited 101 before any honkbox crate compiled - the llama-cpp-sys-4, diffusion-rs-sys and whisper-rs-sys build scripts lost their copied C++ sources and CMake dep-files mid-build (`No such file or directory` from glslc/cc1plus/gmake; the shared `/tmp/cargo-honkbox` build dirs and `llama-cmake-cache` were removed by a concurrent lane that did not hold the serialize lock); see TASK-api-compat-matrix.md Outcome |
| clippy, `bun run check` | not run | UNVERIFIED: outside the lane cargo bounds |

The fixture row box stays unticked until that attempt passes.
