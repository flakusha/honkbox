# TASK: API compat decision matrix

<!-- markdownlint-disable MD013 -->

Status: done (2026-12-06; compat_matrix gate passed)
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

- [x] Each claimed matrix row has a fixture file proving wire behavior against the native route.
- [x] Every non-goal shim from §1 is listed as rejected in the ticket/test, not silently untested.
- [x] No licensing line needed (no weights/models involved).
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

Finalization gates ran on 2026-12-06 during the oldest-first landing; the
verification below supersedes the earlier environment-failure note. No
product defect was found in this lane's diff.

All acceptance boxes are ticked: the gate passed on the landing retry.

Lane gates (2026-12-06, `tree/feat-p2-api-compat-decisions`): rustfmt via
`cargo fmt --all -- --check` PASS; `bunx markdownlint-cli2` on this file
PASS; `giwt plan check-links` PASS; `bun run docs:check` PASS; `bun run
size` PASS (pre-existing overages only); `bun run lint:padding` PASS.
2026-12-06 landing retry: the worktree's vendor tree was missing
`vendor_patches/0009-video-generation-api.patch` (dry-run flagged only that
patch), so the first compile failed at `VideoOutput` in `honkbox-sd-core`
before any compat test ran. `bun scripts/vendor-patches.ts sync` applied it
(exit 0). With the serialized shared target (`/tmp/cargo-honkbox`,
`CARGO_BUILD_JOBS=4`, `--locked`, LLVM 23) the retry passed:
`cargo test --locked -p honkbox-server --test compat_matrix` exit 0 (377
passed, 0 failed, 1 ignored) and `cargo clippy --locked -p honkbox-server
--test compat_matrix -- -D warnings` exit 0. `cargo test --locked -p
honkbox-api-types --lib` and scoped api-types clippy also exit 0;
`bun run codegen:check` and `bun run audit:job-journal` exit 0. Cargo-free
gates: fmt, dprint, docs:check, plan check-links, plan:index:check, size,
lint:padding and typecheck all exit 0. Scoped markdownlint reports only
pre-existing long table rows in `docs/README.md` (10 on master, 12 here:
the two new rows follow the same table style; no repo config raises MD013).

The harness also carries two additions the contract modules of
`TASK-api-error-envelope-map`, `TASK-audio-translations-route-contract`
and `TASK-openai-compat-quirk-contracts` build on: a `hold_slot` case flag
and the shared `run_cases` loop. This file has two tests of its own and
neither uses `hold_slot`.
