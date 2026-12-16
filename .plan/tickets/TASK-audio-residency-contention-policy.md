# TASK: Audio/LLM residency slot-contention policy

Status: in-progress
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

- [ ] Contended STT/TTS/LLM ordering matches the documented policy in stub tests.
- [ ] Queue depth and wait are observable in bounded metrics; no silent latency path remains.
- [ ] No audio hardware, checkpoint, download, or new dependency in any test.


git issue: c12daef

## Outcome

- Still unmet: `AudioContentionPolicy` is a module with tests only - no STT/TTS/LLM route or caller uses it, and its `exposition()` is not mounted into `/metrics`. Queue ordering is proven only in the in-module tests.

written, UNVERIFIED (no build/test by operator order).

- Added `crates/residency/src/audio_contention.rs` (`AudioWorkload`, `AudioContentionPolicy`, `ContentionOutcome`, `ContentionWaiter`, `WorkloadContentionStats`, bounded Prometheus `exposition()`) with a single `mod`/`pub use` re-export in `crates/residency/src/lib.rs`.
- Added stub-free unit tests in `audio_contention.rs` covering STT/TTS queuing behind LLM in FIFO order, LLM queuing behind active audio lease, and bounded metrics exposition.
- Finalization commands: `cargo test --locked -p honkbox-residency`, `cargo test --locked -p honkbox-audio-worker`, `cargo test --locked -p honkbox-server`.
- Known risks: uncompiled/unrun under no-cargo operator order; `crates/residency/src/lib.rs` touch was kept to a single module/re-export block to minimize merge friction with sibling lanes.

## Outcome — 2026-12-16 (lane `feat/next-cut-2026-12-16`, T4 `audio-llm-contention-policy`)

- Written UNVERIFIED (no cargo by operator order). Owed gates: `cargo test --locked -p honkbox-server metrics`, `cargo test --locked -p honkbox-server --test audio_contention`, `cargo test --locked -p honkbox-server --test metrics`, `cargo clippy -p honkbox-server --all-targets -- -D warnings`; plus `cargo fmt --all -- --check`, `bun run docs:check` (these two ran green in-lane).
- Server-side wait observation added: `crates/server/src/metrics.rs` gains `AUDIO_WAIT_ROUTES` (the four `/v1/audio/*` routes), `note_audio_admission_wait`, and the additive `honkbox_audio_admission_wait_seconds{route}` histogram (same 11 buckets as request duration), rendered by `push_audio_wait_family` in `exposition()`.
- All four contending admit sites now measure admission start → `admission::acquire` resolution and record the wait on success: `routes/audio_transcriptions.rs` (transcriptions, translations, streaming diarize) and `routes/audio_speech.rs` (speech). The audio routes already carried real `ROUTES` labels, so nothing moved to `other`.
- Golden extended ADDITIVELY: `metrics/tests.rs` `EXPECTED_FAMILIES` 29 → 30 (+`honkbox_audio_admission_wait_seconds`), route-label vocabulary assert on the `_count` family, and a new `audio_admission_wait_records_by_route` unit test. `docs/guide/configuration.md` `/metrics` drift-rules row added in the same change.
- Docs: "Slot contention" subsection added to `docs/guide/media-capabilities.md` (shared `llm` slot, depth-1 bounded wait vs 429 `gpu_slot_busy`/`queue_timeout`/503, the new metric names). Audio-vs-queue 429 behavior verified against `routes/audio_speech.rs`/`admission.rs`, not the earlier scout summary.
- New integration test `crates/server/tests/audio_contention.rs` (stub `StubStt`/`StubTts` + `ParkOnceLlm` gate pattern from `tests/queue.rs`): route-labeled wait presence, contended speech queues then completes 200, extra concurrent speech gets immediate 429 `gpu_slot_busy` + `Retry-After: 1`, wait count observed. NOT run.
- No `crates/residency` edits in this slice (locked lane); the in-residency `honkbox_ledger_queue_wait_seconds{kind="llm"}` ledger summary remains the kind-level view and is referenced from the doc.
