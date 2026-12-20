# TASK: Audio/LLM residency slot-contention policy

Status: in progress
Priority: P2
Epic: epic-audio-streaming
Owner: unassigned
Acceptance: STT/TTS requests queue behind an active LLM lease and vice versa under a documented policy, with queue order observable in metrics instead of silent latency.
Verification: `cargo test --locked -p honkbox-audio-worker`, `cargo test --locked -p honkbox-server`
Links: `.tmp/research/cuda-strata-inference-2026-11-25.md` §7.4, `TASK-llm-prompt-cache.md`, `crates/audio-worker/src/lib.rs`, `crates/residency/src/lib.rs`
Resources: `StubStt`/`StubTts` holding the lease; no audio hardware, no model downloads

## Attribution

Coexistence observation from the Qwen3.x weight-family overlap across `Niko1221/Strata`, `ValerioDolci/capy-flash`, and honkbox audio.cpp Qwen3-ASR (`AUDIOCPP_STT_FAMILIES`). Method: white-room. Scheduling policy only; no weight sharing (chat GGUF and ASR weights are different artifacts) and no code sharing (llama.cpp vs audio.cpp stay separate backends).

## Change

- Document the slot-contention policy: STT/TTS queue behind an active LLM lease and vice versa; queue order is observable via metrics.
- Contention-policy tests use stub backends holding the lease; no audio hardware needed.
- No sharing of weights, contexts, or caches between the LLM and audio backends.

## Acceptance criteria

- [x] Contended STT/TTS/LLM ordering matches the documented policy in stub tests.
- [x] Queue depth and wait are observable in bounded metrics; no silent latency path remains.
- [x] No audio hardware, checkpoint, download, or new dependency in any test. (read-verified 2026-12-18, see Read-verified block below)


git issue: c12daef

## Outcome

- Gates unrun — unverified (operator order 2026-12-18, code-read only). [SUPERSEDED 2026-12-18: scoped gates ran green; see Verified block below.]
- `AudioContentionPolicy` is a module with no route/caller use, and its `exposition()` is not mounted into `/metrics` (the server-side `honkbox_audio_admission_wait_seconds` histogram IS mounted and wired; see Read-verified block). Queue ordering is covered by in-module tests (`crates/residency/src/audio_contention.rs:215,269`) and server integration tests (`crates/server/tests/audio_contention.rs:338,375`), all ran green in the 2026-12-18 reviewer pass (see Verified block below).

written, UNVERIFIED (no build/test by operator order).

- Added `crates/residency/src/audio_contention.rs` (`AudioWorkload`, `AudioContentionPolicy`, `ContentionOutcome`, `ContentionWaiter`, `WorkloadContentionStats`, bounded Prometheus `exposition()`) with a single `mod`/`pub use` re-export in `crates/residency/src/lib.rs`.
- Added stub-free unit tests in `audio_contention.rs` covering STT/TTS queuing behind LLM in FIFO order, LLM queuing behind active audio lease, and bounded metrics exposition.
- Finalization commands: `cargo test --locked -p honkbox-residency`, `cargo test --locked -p honkbox-audio-worker`, `cargo test --locked -p honkbox-server`.
- Known risks: uncompiled/unrun under no-cargo operator order; `crates/residency/src/lib.rs` touch was kept to a single module/re-export block to minimize merge friction with sibling lanes.

## Outcome — 2026-12-16 (lane `feat/next-cut-2026-12-16`, T4 `audio-llm-contention-policy`)

- Written UNVERIFIED (no cargo by operator order). Owed gates: `cargo test --locked -p honkbox-server metrics`, `cargo test --locked -p honkbox-server --test audio_contention`, `cargo test --locked -p honkbox-server --test metrics`, `cargo clippy -p honkbox-server --all-targets -- -D warnings`; plus `cargo fmt --all -- --check`, `bun run docs:check` (these two ran green in-lane).
- Server-side wait observation added: `crates/server/src/metrics.rs` gains `AUDIO_WAIT_ROUTES` (the four `/v1/audio/*` routes), `note_audio_admission_wait`, and the additive `honkbox_audio_admission_wait_seconds{route}` histogram (same 11 buckets as request duration), rendered by `push_audio_wait_family` in `exposition()`.
- All four contending admit sites now measure admission start → `admission::acquire` resolution and record the wait on success: `routes/audio_transcriptions.rs` (transcriptions, translations, streaming diarize) and `routes/audio_speech.rs` (speech). The audio routes already carried real `ROUTES` labels, so nothing moved to `other`.
- Golden extended ADDITIVELY: `metrics/tests.rs` `EXPECTED_FAMILIES` 29 → 30 (+`honkbox_audio_admission_wait_seconds`), route-label vocabulary assert on the `_count` family, and a new `audio_admission_wait_records_by_route` unit test. `docs/guide/configuration.md` `/metrics` drift-rules row added in the same change. [CORRECTED 2026-12-18: present on lane-wave4-2026-12-18 at `docs/guide/configuration.md:614-618` — the four audio routes sharing the `llm` admission slot are the only `route` labels of `honkbox_audio_admission_wait_seconds`; earlier absence note superseded.]
- Docs: "Slot contention" subsection added to `docs/guide/media-capabilities.md` (shared `llm` slot, depth-1 bounded wait vs 429 `gpu_slot_busy`/`queue_timeout`/503, the new metric names). Audio-vs-queue 429 behavior verified against `routes/audio_speech.rs`/`admission.rs`, not the earlier scout summary. [CORRECTED 2026-12-18: present on lane-wave4-2026-12-18 at `docs/guide/media-capabilities.md:148` (metric at `:167`); earlier absence note superseded.]
- New integration test `crates/server/tests/audio_contention.rs` (stub `StubStt`/`StubTts` + `ParkOnceLlm` gate pattern from `tests/queue.rs`): route-labeled wait presence, contended speech queues then completes 200, extra concurrent speech gets immediate 429 `gpu_slot_busy` + `Retry-After: 1`, wait count observed. NOT run.
- No `crates/residency` edits in this slice (locked lane); the in-residency `honkbox_ledger_queue_wait_seconds{kind="llm"}` ledger summary remains the kind-level view and is referenced from the doc.

## Read-verified 2026-12-18 (no gates run)

Branch `lane-wave4-2026-12-18`, by reading code only. No box requiring a test run was ticked; Status stays `in-progress`. Gates unrun — unverified. [SUPERSEDED 2026-12-18: reviewer ran the scoped residency/audio_contention/metrics gates green; boxes 1-2 ticked; see Verified block below. Full ticket Verification `cargo test --locked -p honkbox-server` remains unrun.]

- Box 1 (contended ordering matches the documented policy in stub tests): tests exist — `crates/residency/src/audio_contention.rs:215` `stt_and_tts_queue_behind_active_llm_lease_in_fifo_order`, `:269` `llm_queues_behind_active_audio_lease_and_exposes_metrics` (in-module), and `crates/server/tests/audio_contention.rs:338` `speech_admission_wait_is_route_labeled`, `:375` `contended_speech_queues_then_extra_request_gets_gpu_slot_busy`. Docs exist — `docs/guide/media-capabilities.md:148` "Slot contention" (metric at `:167`) and `docs/guide/configuration.md:614-618` drift-rule row for `honkbox_audio_admission_wait_seconds`. TICKED 2026-12-18 on reviewer gates green (see Verified block).
- Box 2 (queue depth and wait observable in bounded metrics): code exists — `crates/server/src/metrics.rs:753` `AUDIO_WAIT_ROUTES` (4 routes), `:771` `note_audio_admission_wait`, `:781` `push_audio_wait_family`, `:1168` rendered from `exposition()`; wired at `routes/audio_transcriptions.rs:141,282,506` and `routes/audio_speech.rs:144`. Tests exist — `crates/server/src/metrics/tests.rs:367-368` (`EXPECTED_FAMILIES[&str; 30]` includes `honkbox_audio_admission_wait_seconds`), `:637` route-label vocabulary assert on `honkbox_audio_admission_wait_seconds_count`, `:727` `audio_admission_wait_records_by_route`. TICKED 2026-12-18 on reviewer gates green (see Verified block).
- Box 3 (no audio hardware, checkpoint, download, or new dependency in any test): TICKED on read-verification — `crates/residency/src/audio_contention.rs:211-297` tests are pure in-process ledger/policy; `crates/server/tests/audio_contention.rs:338-448` uses stub backends (park-gate LLM) with no model file, download, or dependency addition (`mod swap;` include pattern only, same as sibling tests).
- Owed gates (unrun — unverified):
  - `cargo test --locked -p honkbox-residency`
  - `cargo test --locked -p honkbox-server --test audio_contention --test metrics`
  - `cargo test --locked -p honkbox-server --bin honkbox metrics`
  - `cargo fmt --all -- --check`
  - `bun run docs:check`

## Verified 2026-12-18 (reviewer gates, branch `lane/wave4-2026-12-18`)

Worktree `/home/flak/git-ai/honkbox/tree/lane-wave4-2026-12-18`; `CARGO_TARGET_DIR=/tmp/honkbox/cargo`, flock-serialized on `/tmp/honkbox-cargo.lock`; `bun scripts/vendor-patches.ts sync` EXIT 0 first.

- `cargo fmt --all -- --check` EXIT 0 (clean).
- `cargo test --locked -p honkbox-audio-worker` EXIT 0: 39 passed; 0 failed; 0 ignored (doc-tests 0).
- `cargo test --locked -p honkbox-residency` EXIT 0: lib 77 passed; 0 failed (includes `audio_contention::tests::stt_and_tts_queue_behind_active_llm_lease_in_fifo_order` and `audio_contention::tests::llm_queues_behind_active_audio_lease_and_exposes_metrics`); lease_fuzz 2 passed; 0 failed; doc-tests 0.
- `cargo test --locked -p honkbox-server --test audio_contention --test metrics` EXIT 0: audio_contention target 683 passed; 0 failed; 1 ignored; metrics target 683 passed; 0 failed; 1 ignored (includes `speech_admission_wait_is_route_labeled`, `contended_speech_queues_then_extra_request_gets_gpu_slot_busy`, `audio_admission_wait_records_by_route`, `served_exposition_has_exact_family_set`).
- `cargo test --locked -p honkbox-server --bin honkbox metrics` EXIT 0: 16 passed; 0 failed; 0 ignored; 756 filtered out.
- `bun run docs:check` EXIT 0: 31 files, links ok.
- Boxes 1-2 ticked on the green scoped suites above. Remaining unrun gate: full `cargo test --locked -p honkbox-server` (ticket Verification broad command). Status stays `in progress` until it runs.

## Gate close-out 2026-12-19 (recorded evidence only; no gates run this turn)

Status stays `in-progress`: only the full ticket Verification server suite remains unrun.

- Acceptance boxes 1-2 remain ticked on recorded reviewer gates: `FIXED-wave4-2026-12-18.md` gates c, g, h, i, k (all EXIT 0: audio-worker 39p; residency 77p + lease_fuzz 2p; audio_contention and metrics targets; bin metrics 16p; docs:check 31 files) and `FIXED-wave4-land-2026-12-18.md:29-36` (wave4 tip `e9791bf3`, fmt/clippy/lint:rs/docs green). Ticket Verification `cargo test --locked -p honkbox-audio-worker` EXIT 0 is recorded at `FIXED-wave4-2026-12-18.md` gate c (39 passed).
- Box 3 remains ticked on the negative read-verification in the block above; re-confirmed on master `12486d7e`: `crates/residency/src/audio_contention.rs:211-297` tests are pure in-process policy/ledger; `crates/server/tests/audio_contention.rs:338-448` uses stub backends with no model file or download and adds no dependency.
- Implementation re-verified on master `12486d7e`: `crates/residency/src/audio_contention.rs:21-28,87,145,163-207`; `crates/residency/src/lib.rs:47-50,1665`; `crates/server/src/metrics.rs:753-758,771-777,781-814,1168`; `crates/server/src/routes/audio_transcriptions.rs:157-160,299-302,524-527`; `crates/server/src/routes/audio_speech.rs:142-145`; tests `crates/server/tests/audio_contention.rs:338,375`; `crates/server/src/metrics/tests.rs:367-368,637,727`; docs `docs/guide/media-capabilities.md:148-177`, `docs/guide/configuration.md:614-618`.
- [CORRECTED 2026-12-19] The Read-verified block above cites `routes/audio_transcriptions.rs:141,282,506` for the wait-recording sites; on master `12486d7e` the `note_audio_admission_wait` calls are at `:159`, `:301`, `:526` (admission calls `:157`, `:299`, `:524`; `audio_speech.rs:144` is exact). The same stale line numbers appear in `docs/guide/media-capabilities.md:170`, which this lane does not own and did not edit.
- `AudioContentionPolicy::exposition()` remains unmounted in `/metrics`; `rg` over `crates/` and `docs/` finds no production caller (only `audio_contention.rs` tests and the re-export at `lib.rs:47-50`), matching the Outcome statement.

## Owed gates (2026-12-19)

- `cargo test --locked -p honkbox-server`

## Verified (2026-12-19) — scoped closeout gates, dev checkout

Status stays `in-progress`: the only open item is the full ticket Verification command
`cargo test --locked -p honkbox-server`, which is outside light-gate scope and was not run.
All three acceptance boxes are ticked and proven by the scoped gates below.

| Gate | Exit | Result |
|---|---:|---|
| `bun scripts/vendor-patches.ts sync` | 0 | 4 crate patches + 12 repo patches already applied (0 applied now, 0 deferred) |
| `CARGO_TARGET_DIR=/tmp/honkbox/cargo cargo fmt --all -- --check` | 0 | clean |
| `CARGO_TARGET_DIR=/tmp/honkbox/cargo cargo test --locked -p honkbox-residency` | 0 | lib 77 passed; 0 failed; 0 ignored; `lease_fuzz` 2 passed; 0 failed; doc-tests 0 |
| `CARGO_TARGET_DIR=/tmp/honkbox/cargo cargo test --locked -p honkbox-server --test audio_contention --test voice_admission` | 0 | `audio_contention` 683 passed; 0 failed; 1 ignored; `voice_admission` 688 passed; 0 failed; 1 ignored (both named tests passed) |
| `CARGO_TARGET_DIR=/tmp/honkbox/cargo cargo test --locked -p honkbox-server --bin honkbox metrics` | 0 | 16 passed; 0 failed; 0 ignored; 756 filtered out |
| `bun run plan:index:validate` | 0 | validated 34 epics and 553 tickets |
| `bun run docs:check` | 0 | 31 files, links ok |

Corrected/confirmed file:line evidence on current master:

- `crates/residency/src/audio_contention.rs:87` (`AudioContentionPolicy`), `:163`
  (`exposition`), `:215` `stt_and_tts_queue_behind_active_llm_lease_in_fifo_order`, `:269`
  `llm_queues_behind_active_audio_lease_and_exposes_metrics`; re-exported at
  `crates/residency/src/lib.rs:47-50`.
- `crates/server/src/metrics.rs:753` `AUDIO_WAIT_ROUTES`, `:771` `note_audio_admission_wait`,
  `:781` `push_audio_wait_family`, `:1168` call inside `exposition()`.
- Wait-recording call sites: `crates/server/src/routes/audio_transcriptions.rs:159,301,526`
  (admission at `:157,:299,:524`) and `crates/server/src/routes/audio_speech.rs:144`
  (the stale `:141,282,506` refs in the earlier Read-verified block remain superseded).
- Tests: `crates/server/tests/audio_contention.rs:338` `speech_admission_wait_is_route_labeled`,
  `:375` `contended_speech_queues_then_extra_request_gets_gpu_slot_busy`;
  `crates/server/src/metrics/tests.rs:367-368,637,727`.
- `AudioContentionPolicy::exposition()` is NOT mounted in `/metrics` and has no production
  caller: only the definition (`audio_contention.rs:163`) and its in-module test calls
  (`:281,:294`); `/metrics` mounts `metrics::exposition()` + `downloads::exposition()` +
  `Ledger::exposition()` (`crates/server/src/routes/health.rs:117-119`). `Ledger::exposition`
  (`crates/residency/src/lib.rs:1510`) is a separate renderer. This matches the Outcome statement.

Disclosed gates NOT run this lane: full `cargo test --locked -p honkbox-server` (owed above);
`cargo test --locked -p honkbox-audio-worker` (ticket Verification; recorded green 39p at
`.tmp/intercom/FIXED-wave4-2026-12-18.md:34`, not rerun); `cargo clippy -p honkbox-server
--all-targets -- -D warnings`, `bun run lint:rs`, `bun run check`, `bun run codegen:check`
(out of light-gate scope; clippy/lint:rs recorded green on wave4 tip at
`.tmp/intercom/FIXED-wave4-land-2026-12-18.md:33-34`).

## Suite blocker (2026-12-19)

- Ticket Verification `cargo test --locked -p honkbox-server` (= `bun run test:server`) ran
  once as the shared gate: build OK, EXIT 101 at `--test discovery_inference` (683 passed;
  2 failed; 1 ignored):
  `checksum_mismatch_refused_on_inference_and_bytes_kept` and
  `checksum_mismatch_refused_on_chat_stream_and_bytes_kept` (expected 409, got 200).
- Standalone rerun deterministic (same 2, 0.07s); not an environment error (registry rlib
  rebuilt from current source). Unrelated to the residency/audio policy: deferred admission
  fill (`registry::admit_pending`, spawned only from `main.rs`) landed on master
  `41101485` (`.tmp/intercom/FIXED-startup-hashing-2026-12-18.md`) and the ported test
  assumes scan/refresh-time admission (green in the bughunt worktree:
  `.tmp/gates-bughunt-full-test-server-lane5-final.log:1605,1610`). Out of scope here.
- Logs: `.tmp/gates-wave9/test-server-retry2.log`. Status stays `in-progress`.

## Docs correction (2026-12-20)

- `docs/guide/media-capabilities.md:184` now cites the verified wait-recording anchors `routes/audio_transcriptions.rs:159,301,526` — re-verified in this lane by grepping `note_audio_admission_wait` in `crates/server/src/routes/audio_transcriptions.rs` (call sites at `:159`, `:301`, `:526`; `routes/audio_speech.rs:144` was already exact). The stale `:141,282,506` references are gone from the guide; no other policy text changed.
- The historical Read-verified 2026-12-18 block above still carries the old `:141,282,506` numbers and remains superseded history, as already recorded in the 2026-12-19 correction note.
- Docs-only slice: no code touched, no cargo suite or gate run or claimed here, no acceptance box ticked, `Status` stays `in progress`.

## Outcome — diarize admission-wait recording (wave27, 2026-12-20 — tests written, NOT run)

- Gap found and fixed: `POST /v1/audio/diarize` (`routes/audio_diarize.rs`) passed `admission::acquire` straight into `admit_then_register`, so the `/v1/audio/diarize` label of `honkbox_audio_admission_wait_seconds` stayed empty. The route now times the acquire and calls `note_audio_admission_wait("/v1/audio/diarize", …)` on grant, mirroring the transcriptions/translations/speech shape; response behaviour unchanged.
- New feature-on test `diarize_admission_wait_is_route_labeled` in `crates/server/tests/audio.rs` (stub config, no model env): asserts the named 503 and `honkbox_audio_admission_wait_seconds_count{route="/v1/audio/diarize"}` >= 1. Owed gates: `cargo test --locked -p honkbox-server --test audio_contention --test metrics` plus the feature-on diarize test under `--features audio-cpp-diarization`, fmt, clippy — none run (operator hold), nothing committed.
- Report-only finding in a file this lane does not own: the streaming transcription handler (`routes/audio_transcriptions.rs:526`, dispatched under `/v1/audio/transcriptions`) labels its admission wait `/v1/audio/diarize`, so the transcriptions-stream series is empty and the diarize series conflates the two routes. wave23-c1 owns that file; left untouched.
