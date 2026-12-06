# TASK: API compat decision matrix

<!-- markdownlint-disable MD013 -->

Status: in-progress
Priority: P2
Epic: epic-capabilities-contract
Owner: compat-decisions-lane
Acceptance: each claimed compat row has a fixture proving wire behavior against the native route; broad shims listed as explicit non-goals
Verification: `cargo test --locked -p honkbox-server --test compat_matrix`
Links: `.tmp/research/api-provisioning-extended-fields-2026-11-25.md` §1; `crates/server/src/routes/chat.rs`; `crates/server/src/routes/embeddings.rs`
Resources: per-test tmp dirs; fixture JSON under `tests/fixtures/compat/`; port 0; no shared state

## Change

- Add one fixture per claimed row: `chat-completions-min.json`, `embeddings-min.json`, `stt-min.json`, `tts-min.json`, `images-native.json`, `models-list.json`.
- Claim only the subset in the matrix (Ollama-style chat core, single-input embeddings, whole-upload transcription, single-voice speech, native image DTO, registry-slug model list).
- Keep `keep_alive` TTL duration grammar as [UNKNOWN] operator decision (seconds vs duration-string).
- Explicit non-goals (reject): broad KoboldAI/Ollama/A1111/ComfyUI/Whisper/XTTS all-at-once shims; `functions`/`response_format`/`logit_bias` variants; batch/variable-encoding embeddings; streaming-voice/diarization params; full `voice+speed` matrix; A1111 `/sdapi/v1/*` and ComfyUI `/prompt` passthrough claimed as compat; Ollama `show`/`ps` detail and Modelfile round-trip.

## Rejected shims (explicit non-goals, per row)

- chat-completions: legacy `functions` tool API and Jan cloud-provider fields (sent, ignored: probed); KoboldAI `/api/v1/generate`, Ollama `/api/chat`, `/api/tags` (404: probed); `response_format` / `logit_bias` variants (listed).
- embeddings: LocalAI rerank-as-embedding and variable-encoding shims (listed). Batch input is served natively today, outside this row.
- stt: whisper.cpp server `POST /inference` (UI fallback, no API handler: probed); XTTS/Parler streaming-voice params and realtime diarization (listed).
- tts: unsupported container is a named 400 (probed); XTTS `POST /tts_to_audio` (UI fallback: probed); `voice+speed` matrix and multi-speaker/Dia params (listed).
- images-native: A1111 `/sdapi/v1/txt2img` and ComfyUI `/prompt` (UI fallback: probed); `/comfyui/prompt` (router 404: probed).
- models-list: Ollama `/api/show`, `/api/ps`, `/api/create` (404: probed).
- Broad KoboldAI/Ollama/A1111/ComfyUI/Whisper/XTTS all-at-once shim: rejected outright; `keep_alive` TTL grammar stays an operator decision.

## Acceptance criteria

- [ ] Each claimed matrix row has a fixture file proving wire behavior against the native route.
- [ ] Every non-goal shim from §1 is listed as rejected in the ticket/test, not silently untested.
- [ ] No licensing line needed (no weights/models involved).
git issue: 2f24d4c

## Outcome

Written, UNVERIFIED — operator order 2026-12-03/04: no cargo or bun test
command ran in this lane, so the harness was never compiled or run. Only
`rustfmt --edition 2024` (harness) and `bunx dprint fmt` (fixtures) ran.

- `crates/server/tests/compat_matrix.rs`: one app (stub workers, five-entry
catalog, no data dir) serves every row. Fixture documents are parsed with
  serde; `expect` supports status, content-type prefix, raw body
  prefix/suffix, and RFC 6901 JSON pointers (a `*` segment fans out over an
  array) for equals / string-prefix / positive / registry-slug / exact-set /
  array-length / non-empty-array / absent rules. All mismatches are
  collected so one run reports the whole matrix.
- `claimed_rows_pass_their_fixtures`: every `cases` entry is sent to the
  native route (JSON and multipart bodies) and must match.
- `rejected_shims_are_listed_and_not_served`: every fixture must list at
  least one rejected shim; each entry carrying a probe is sent and must
  answer as written (404, the static UI fallback, or the named 400), and an
  entry with neither a probe nor `listed_only: true` panics.
- Fixtures under `crates/server/tests/fixtures/compat/`: the six named in
  the Change list. Each carries `notes` for decisions where the research row
  and the shipped wire differ (images: OpenAI-images shape shipped with
  REQ-10; models: no digest field on `GET /v1/models`, so slugs only;
  embeddings: single-input subset claimed).
- GPU-slot requests are serialized on a binary-local `SLOT_LOCK`; no shared
  state, port 0 per `TestServer`, no model, GPU or network.

Finalization must run, in order: `cargo test --locked -p honkbox-server
--test compat_matrix`; `bun run audit:job-journal` (the harness includes
`job_journal.rs` once); `cargo clippy --workspace --all-targets -- -D
warnings`; `cargo fmt --all -- --check`.

`Status` stays `in-progress` and the boxes stay unticked until those pass.

Lane gates (2026-12-06, `tree/feat-p2-api-compat-decisions`): rustfmt via
`cargo fmt --all -- --check` PASS; `bunx markdownlint-cli2` on this file
PASS; `giwt plan check-links` PASS; `bun run docs:check` PASS; `bun run
size` PASS (pre-existing overages only); `bun run lint:padding` PASS.
`cargo test --locked -p honkbox-server --test compat_matrix`:
SKIPPED-shared-target-dir-unstable - cancelled by the 2026-12-06 gate policy update; the attempt already in flight is recorded here. Outcome: UNVERIFIED. The single end-of-lane attempt
(2026-12-06 11:23:43-11:24:03, `flock -w 600 /tmp/cargo-honkbox/serialize-codegen.lock
timeout 2700 cargo test --locked -p honkbox-server --test compat_matrix`) exited
101 after 20 s, before any honkbox crate compiled: the llama-cpp-sys-4,
diffusion-rs-sys and whisper-rs-sys build scripts lost their copied C++
sources and CMake dependency files mid-build (`glslc: error: cannot open
input file`, `fatal error: ggml-common.h: No such file or directory`,
`opening dependency file ...: No such file or directory`). Afterwards the
attempt's own `debug/build/{llama-cpp-sys-4,diffusion-rs-sys,whisper-rs-sys}-*`
directories and `/tmp/cargo-honkbox/llama-cmake-cache` no longer existed,
and a `cargo test` from `tree/feat-p3-video-jobs` was running against the same
target dir. [INFERENCE] that run (or a lane cleanup of `/tmp/cargo-*`)
removed them while this attempt was in flight. The new test names never
reached the test runner, so every compat row of this lane is still unverified
by execution; finalization owes exactly that command.

The harness also carries two additions the contract modules of
`TASK-api-error-envelope-map`, `TASK-audio-translations-route-contract`
and `TASK-openai-compat-quirk-contracts` build on: a `hold_slot` case flag
and the shared `run_cases` loop. This file has two tests of its own and
neither uses `hold_slot`.
