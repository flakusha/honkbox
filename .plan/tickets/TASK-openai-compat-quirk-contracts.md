# TASK: pin OpenAI compat request-shape quirks as contracts

<!-- markdownlint-disable MD013 -->

Status: in-progress
Priority: P2
Epic: epic-capabilities-contract
Owner: compat-decisions-lane
Acceptance: targeted contract tests (and matching doc notes) pin the remaining OpenAI-compat request-shape quirks that are intentionally accepted/clamped today, and a small decision note states whether each stays "accept/clamp/warn" or becomes a named reject; no tool_choice/parallel_tool_calls scope (already covered).
Verification: `cargo test --locked -p honkbox-server --test compat_matrix` (or a dedicated compat-quirks test target added by this ticket); `bun run check`
Links: `.tmp/research/api-request-formats-schemas-2026-12-05.md` (§1-§4, open questions); `.tmp/research/api-endpoints-inventory-2026-12-05.md`; `.tmp/research/honkbox-uncovered-questions-next-research-2026-12-05.md` (§2); `TASK-api-compat-matrix.md`; `TASK-llm-tool-choice-contract.md` (done; excludes tool_choice/parallel_tool_calls)
Resources: per-test app/stub workers; no model/GPU/network; fixture JSON under `crates/server/tests/fixtures/compat/` or inline request bodies

## Decision (2026-12-06): keep the `n` clamp and the `batch` reject

The split stays and is documented in `docs/guide/openai-compat.md`. `n`
is OpenAI compat leniency (clamped to 1 to 4 with a warning, never a 400);
`batch` is a honkbox extension paying for every variant under one job and
GPU lease, so an out-of-range value is the named 400 `invalid_batch`, and
`n` with `batch` is `batch_conflicts_with_n`. Normalizing to one policy
would break one of the two contracts; if anyone wants it, that is a
separate ticket. No runtime behavior changed here.

## Change

- Pin OpenAI chat model-required behavior: `POST /v1/chat/completions` rejects omitted/empty `model` with 400 `model_required` naming the alias/slug contract, while native `/v1/chat` keeps its default-model path (`crates/server/src/routes/openai_chat.rs:118-170`; native path `crates/server/src/routes/chat.rs:78-183` with the empty-model fallback at `crates/server/src/routes/ui.rs:28-42`, default at `:33-35`; `crates/api-types/src/api/chat_openai.rs:218-327`).
- Pin undeclared OpenAI chat-completions key handling as an explicit contract: unknown keys are accepted/ignored by serde default behavior today (`crates/api-types/src/api/chat_openai.rs:188-190,212-327` documents accepted/ignored unknown-key behavior); test must name this as intentional compat leniency (or the decision below flips it to reject with a schema change ticket).
- Pin images count validation split: `n` is clamped to `[1, 4]` with warn/never-400, while `batch` is strict-bounded and out-of-range is a named 400; `batch` cannot silently override the `n` clamp path (`crates/server/src/routes/images_generate.rs:646-666`; actual clamp/warn at `crates/server/src/routes/images_inputs.rs:121-141,209-215,234`; `crates/api-types/src/api/images.rs:62-75`).
- Pin TTS `response_format` contract: supported set is `wav|pcm|flac|opus`; `pcm` means raw little-endian s16 mono with no container and `Content-Type: audio/pcm-s16le` (`crates/server/src/routes/audio_speech.rs:22-52,75-95,149-188`). Unsupported format returns a 400 in the OpenAI error envelope listing the supported formats; today it carries `error.type = invalid_request_error` but no `error.code` (`:43-51`), so pin the envelope type, not a nonexistent code.
- Add a short decision note (ticket body/outcome or `docs/guide/*` note, whichever fits repo convention) for the only real normalization question in scope: keep the `n` clamp vs `batch` reject split as documented behavior, or normalize to one policy. Default recommendation: keep split, document reason (OpenAI `n` compat leniency vs honkbox batch/grid extension). Any normalization is a separate follow-up ticket; no runtime behavior change lands here.

## Acceptance criteria

- [ ] Contract tests cover: OpenAI chat missing/empty `model` -> 400 `model_required`; undeclared chat-completions key is ignored/accepted; `n>4` clamps (no 400) while invalid `batch` is a named 400; TTS `pcm` returns raw s16le mono `audio/pcm-s16le` and unsupported format returns a 400 with OpenAI `invalid_request_error` listing supported formats (no `error.code` claim).
- [ ] Tests assert the existing behavior explicitly (no silent drift), with comments/fixture names that distinguish "intentional compat quirk" from bug.
- [x] The ticket records a decision for the `n` clamp vs `batch` reject split (keep split + document by default). Normalization requires a separate ticket; no runtime behavior change lands in this ticket.
- [ ] No overlap with `TASK-llm-tool-choice-contract.md` (tool_choice/parallel_tool_calls) and no broad shim work from `TASK-api-compat-matrix.md` non-goals.

## Caveats

- OpenAI-client expectations conflict: some clients expect strict 400s for unknown fields/unsupported values, others expect lenient ignores; changing leniency is a wire-compat break.
- `pcm` is raw (no WAV header) by design; "PCM" is ambiguous across clients, so docs/tests must name byte order, width, channels, and no-container semantics.
- `n` clamp is user-visible lossy behavior; warning/contract must remain observable (do not make it silently clamp).
- Keep tests deterministic and local-only; no model downloads, no live provider.

## Non-goals

- No tool_choice/parallel_tool_calls behavior changes (covered by `TASK-llm-tool-choice-contract.md`).
- No new OpenAI/A1111/ComfyUI shim surfaces (see `TASK-api-compat-matrix.md` rejected rows).
- No `/v1/completions` legacy text-completions surface.
- No audio translation route expansion beyond what existing compat-matrix/endpoint-inventory tickets cover.

## Sources

- `.tmp/research/api-request-formats-schemas-2026-12-05.md` (request/validation/quirk matrix, open questions).
- `.tmp/research/honkbox-uncovered-questions-next-research-2026-12-05.md` (§2 API request formats/schemas).
- Code anchors: `crates/server/src/routes/openai_chat.rs:118-170,182-219`; `crates/server/src/routes/chat.rs:78-183`; `crates/server/src/routes/ui.rs:28-42`; `crates/api-types/src/api/chat_openai.rs:167-327`; `crates/server/src/routes/images_generate.rs:601-667,1281-1423`; `crates/server/src/routes/images_inputs.rs:121-141,187-240`; `crates/api-types/src/api/images.rs:8-75,93-160`; `crates/server/src/routes/audio_speech.rs:22-95,150-195`.

## Outcome

- Pins: `crates/server/tests/compat_matrix/openai_compat_quirks.rs`, a
  module of the one `compat_matrix` test binary, over
  `crates/server/tests/fixtures/compat/openai-quirks.json`: model omitted
  and empty (400 `model_required`), undeclared keys ignored, native chat
  empty model (startup pipeline), `n: 99` clamped to 4, `batch: 0`
  (`invalid_batch`), `n` with `batch` (`batch_conflicts_with_n`), speech
  format outside the set (400 naming the formats, `code` null). Case names
  start with `leniency:`, `named reject:` or `default-model path:`.
- `pcm_is_the_raw_little_endian_s16_mono_master`: the `pcm` body equals the
  stub worker PCM16 as little-endian bytes, `wav[44..]` equals it, the
  content type is `audio/pcm-s16le`.
- Doc notes: `docs/guide/openai-compat.md` (new) plus a `docs/README.md`
  row.
- No runtime behavior change.

| Gate | Command | Result |
| --- | --- | --- |
| rustfmt | `cargo fmt --all -- --check` | PASS, exit 0 (2026-12-06) |
| JSON format | `bunx dprint check crates/server/tests/fixtures/compat/` | PASS, exit 0 (2026-12-06) |
| markdown | `bunx markdownlint-cli2` on this file and the guide page | PASS, exit 0 (2026-12-06) |
| docs links | `bun run docs:check` | PASS, exit 0 (2026-12-06) |
| plan links | `giwt plan check-links` | PASS, exit 0 (2026-12-06) |
| server tests | `cargo test --locked -p honkbox-server --test compat_matrix` | SKIPPED-shared-target-dir-unstable - gate cancelled by the 2026-12-06 policy update; the attempt in flight: the single end-of-lane attempt (2026-12-06 11:23:43-11:24:03) exited 101 before any honkbox crate compiled - the llama-cpp-sys-4, diffusion-rs-sys and whisper-rs-sys build scripts lost their copied C++ sources and CMake dep-files mid-build (`No such file or directory` from glslc/cc1plus/gmake; the shared `/tmp/cargo-honkbox` build dirs and `llama-cmake-cache` were removed by a concurrent lane that did not hold the serialize lock); see TASK-api-compat-matrix.md Outcome |

The two test-side acceptance boxes stay unticked until that attempt passes.
