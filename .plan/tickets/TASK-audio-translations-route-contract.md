# TASK: pin `/v1/audio/translations` request-shape contract

<!-- markdownlint-disable MD013 -->

Status: in-progress
Priority: P2
Epic: epic-capabilities-contract
Owner: compat-decisions-lane
Acceptance: a local-only compat fixture pins the mounted multipart contract for `POST /v1/audio/translations` — accepted fields, the closed `response_format` set, and the named `language` rejection — without changing the STT engine or adding a route; error-envelope rows for this surface belong to `TASK-api-error-envelope-map.md`.
Verification: `cargo test --locked -p honkbox-server --test compat_matrix` (or a dedicated `audio_translations_contract` fixture target added by this ticket); `bun run check`.
Links: `.tmp/research/honkbox-gap-tickets-review-2026-12-05.md:56`; `.tmp/research/honkbox-uncovered-questions-next-research-2026-12-05.md:65`; `.tmp/research/api-endpoints-inventory-2026-12-05.md:53-54`; `TASK-audiocpp-stt-provider.md:27-31` (whisper owns translations); `TASK-openai-compat-quirk-contracts.md` (non-goal:39, no translation expansion there).
Resources: per-test app/stub worker; local multipart audio fixture bytes (no model download, no GPU, no network).

## Change

- Add fixture cases for the mounted handler `crates/server/src/routes/audio_transcriptions.rs:190-218` (utoipa contract: multipart `file`, optional `model`, `response_format`, `sample_rate`; no `language`) and its adapter `crates/server/src/salvo_routes/specials.rs:129-139`.
- Pin the named rejection path: a supplied `language` field returns 400 with the exact message "`language is not a /v1/audio/translations field: the output is always English`" (`audio_transcriptions.rs:227-237`); an unsupported `response_format` returns 400 listing the four supported values (`audio_transcriptions.rs:238-249`). Do not soften either into an ignore.
- Pin success shapes against the DTOs: `json` → `TranscriptionText`, `verbose_json` → `TranscriptionVerbose` with segments (`crates/api-types/src/api/audio.rs:5-23`); `srt`/`vtt` return text bodies with the honkbox stream-shape branches at `audio_transcriptions.rs:159-185`. Assert the output language is English via the translate task path, not by parsing prose.
- Keep the fixture status/format assertions only: envelope type/code maps live in `TASK-api-error-envelope-map.md`, and no new provider or engine path is introduced (`TASK-audiocpp-stt-provider.md:27-31` already records the honest named rejection for audio.cpp `translate`).

## Acceptance criteria

- [ ] Fixtures assert accepted multipart fields `file`, `model?`, `response_format?`, `sample_rate?` and reject `language` with the named 400 message above.
- [ ] `response_format` set is exactly `json | verbose_json | srt | vtt`; a bad value is a 400 that lists all four and is not silently defaulted.
- [ ] Success bodies match `TranscriptionText` / `TranscriptionVerbose` for JSON modes and text bodies for `srt`/`vtt`; no streaming additions on this route.
- [ ] No STT backend, model, route, or DTO change; no overlap with the per-surface error-envelope ticket.
- [ ] Tests are deterministic and local-only: no live Horde/ComfyUI/provider, no model download, no GPU lease.

## Caveats

- The shared multipart parser accepts `language` for transcriptions; this ticket pins that translations reject it, so a future parser change cannot silently widen the contract.
- Whisper.cpp owns the translate task in the current build; do not claim audio.cpp or stub parity here.
- `sample_rate` handling is shared with transcriptions; pin its presence but do not re-test transcription semantics.

## Non-goals

- No error-envelope matrix, `error.type`/`error.code` assertions, or 501/502 status table (`TASK-api-error-envelope-map.md`).
- No `/v1/audio/transcriptions` behavior change, no legacy `/v1/transcribe` work, no new audio route.
- No engine selection flags or provider-specific translate implementations.

## Outcome

- Pins: `crates/server/tests/compat_matrix/audio_translations_contract.rs`,
  a module of the one `compat_matrix` test binary, over
  `crates/server/tests/fixtures/compat/audio-translations.json`: `file`,
  `model`, `response_format` and `sample_rate` accepted; `json` and
  `verbose_json` shapes, `srt` and `vtt` text bodies; `language` and an
  unknown `model` as named 400s; a bad `response_format` naming all four
  values; `?stream=true` and unknown fields ignored.
- Translate task: `translations_run_the_translate_task_with_no_language`
  swaps in a recording STT stub and asserts the worker request is
  `(language: None, translate: true)` on translations and
  `(Some("fr"), false)` on transcriptions.
- Harness (additive): `file_kind: wav|pcm` on multipart fixture requests.
- No STT backend, model, route or DTO change.

| Gate | Command | Result |
| --- | --- | --- |
| rustfmt | `cargo fmt --all -- --check` | PASS, exit 0 (2026-12-06) |
| JSON format | `bunx dprint check crates/server/tests/fixtures/compat/` | PASS, exit 0 (2026-12-06) |
| markdown | `bunx markdownlint-cli2` on this file | PASS, exit 0 (2026-12-06) |
| plan links | `giwt plan check-links` | PASS, exit 0 (2026-12-06) |
| server tests | `cargo test --locked -p honkbox-server --test compat_matrix` | SKIPPED-shared-target-dir-unstable - gate cancelled by the 2026-12-06 policy update; the attempt in flight: the single end-of-lane attempt (2026-12-06 11:23:43-11:24:03) exited 101 before any honkbox crate compiled - the llama-cpp-sys-4, diffusion-rs-sys and whisper-rs-sys build scripts lost their copied C++ sources and CMake dep-files mid-build (`No such file or directory` from glslc/cc1plus/gmake; the shared `/tmp/cargo-honkbox` build dirs and `llama-cmake-cache` were removed by a concurrent lane that did not hold the serialize lock); see TASK-api-compat-matrix.md Outcome |

Acceptance boxes stay unticked until that attempt passes.
