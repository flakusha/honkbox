# TASK: Voice turn detection composition

Status: done
Priority: P1
Epic: epic-audio-streaming
Owner: surfaces-lane
Acceptance: VAD probabilities plus STT partials produce a named
end-of-utterance event from silence timeout plus minimum speech duration;
semantic-stop classification is explicitly deferred, timers are bounded, and
neither mic/speaker devices nor LLM/TTS stages are required. Event records keep
sequence and wall time but exclude them from replay hashes.
Verification: `cargo test --locked -p honkbox-audio-worker`;
`cargo test --locked -p honkbox-server --test voice_turn_detection`;
`cargo fmt --all -- --check`
Links: `.tmp/research/realtime-voice-pipeline-2026-11-26.md` §§2, 4–5;
`TASK-audio-vad-surface.md`; `FEAT-streaming-stt.md`;
`TASK-realtime-envelope-contract.md`
Resources: stub VAD-frame and STT-partial fixtures; no audio hardware, models,
downloads, fixed ports, or global VAD state

## Change

- Add one internal turn detector consuming existing VAD decisions and ordered
  STT partials; emit a named end-of-utterance event on a bounded hangover timer.
- Require minimum sustained speech before a new turn opens; document the
  backchannel false-trigger ceiling instead of claiming a semantic classifier.
- Reuse `determinism::stage_stream` for replay ids; exclude wall clock from the
  canonical key.

## Parallel/resource contract

Each test owns its frame/partial sequence and detector instance. No shared
worker session, fixed port, or ordering dependence; teardown drops every timer.

## Non-goals

No socket-driven realtime transport, device echo cancellation, semantic
interruption classifier, provider-specific STT/TTS work, or playback.

git issue: fa8aa45

## Outcome

Status: done — verified 2026-12-18 (see Verified block below).

- Portable VAD contract in `crates/audio-worker/src/lib.rs`: `VAD_SPEECH_THRESHOLD` at line 143; `VadFrameDecision` struct at lines 149-158 with `validate`/`is_speech` at lines 162-181 (no `ort` dependency). Validation test `vad_frame_decision_validates_bounds_and_threshold` at `crates/audio-worker/src/tests.rs:244-276` (test attribute line 244, fn line 245).
- Turn detector in `crates/server/src/voice_turn_detection.rs` (module registered at `crates/server/src/main.rs:60`): `VoiceTurnDetector` at lines 282-289 (impl lines 291-581); `TurnEventKind::{TurnStarted, EndOfUtterance}` at lines 189-194; `EndOfUtteranceReason::{SilenceTimeout, MaxTurnDuration}` at lines 199-204; `TurnEvent` at lines 209-232 with `compute_replay_hash` at lines 238-257 excluding `seq` and `wall_time_ms` while the event keeps both; `TurnDetectorConfig` at lines 101-160; `TurnDetectorError` at lines 52-71. `SEMANTIC_STOP_POLICY = "deferred"` at line 34 and the backchannel false-trigger ceiling is documented at lines 10-14. Enforces `min_speech_ms`, bounded `silence_timeout_ms`, `max_turn_duration_ms`, `MAX_PARTIALS_PER_TURN` (line 48), monotonic sequence validation (`ingest_partial`/`ingest_vad`), and deterministic `turn_id` from `crate::jobs::determinism::stage_stream` (`crates/server/src/jobs.rs:24-25` re-exports `crates/server/src/determinism.rs:261`; called at `voice_turn_detection.rs:296` and `:522`).
- Integration test suite `crates/server/tests/voice_turn_detection.rs` mounts the module at lines 22-23 and imports at lines 25-30; tests at lines 50-124, 126-140, 142-179, 181-262 (`sustained_speech_and_silence_hangover_emit_named_end_of_utterance` line 51, `brief_backchannel_below_min_speech_does_not_open_turn` line 127, `replay_hash_and_turn_id_are_deterministic_and_exclude_wall_clock_and_seq` line 143, `bounded_timers_max_turn_duration_and_invalid_inputs_are_enforced` line 182).
- Owed gates (unrun — unverified):
  - `cargo test --locked -p honkbox-audio-worker`
  - `cargo test --locked -p honkbox-server --test voice_turn_detection`
  - `cargo fmt --all -- --check`
  `bun run codegen:check` is not needed for this slice: no DTO/OpenAPI surface changed.
- Known risks: code and tests were formatted with `rustfmt --edition 2024` only and remain UNRUN.

## Read-verified 2026-12-18 (wave4, no gates run)

Read-only verification in `tree/lane-wave4-2026-12-18` (base master `1f3956e3`).
Nothing compiled, tested, or linted. Ticket has no checkbox list; acceptance
clauses below are read-provable unless marked run-dependent. Status unchanged. [SUPERSEDED 2026-12-18: all three Verification gates ran green; Status is now done; see Verified block below.]
No stale/false Outcome claims found requiring inline `[CORRECTED 2026-12-18]`
annotations; minor clarifications are recorded in the evidence below.

- Outcome claim: `VadFrameDecision` + `VAD_SPEECH_THRESHOLD` in
  `crates/audio-worker/src/lib.rs` (portable, no `ort`): confirmed
  `src/lib.rs:143` (`VAD_SPEECH_THRESHOLD`), `src/lib.rs:149-158`
  (`VadFrameDecision`), `src/lib.rs:160-181` (`validate`, `is_speech`);
  unconditional (not behind `vad`/`ort` feature; `ort` is optional in
  `crates/audio-worker/Cargo.toml:11,28`). Validation tests exist at
  `src/tests.rs:244-276`, compiled via `#[cfg(test)] #[path = "tests.rs"]
  mod tests;` at `src/lib.rs:504-506`.
- Outcome claim: `crates/server/src/voice_turn_detection.rs` types and
  behavior: `TurnDetectorError` at `src/voice_turn_detection.rs:51-71` actually
  carries `InvalidConfig`, `InvalidVadFrame`, `OutOfOrderSequence`, and
  `PartialsLimitExceeded` (Outcome list omits the last two — clarification,
  not correction); `TurnDetectorConfig` `:100-112`; `TurnEvent` `:208-232`;
  `TurnEventKind::{TurnStarted, EndOfUtterance}` `:187-194`;
  `EndOfUtteranceReason::{SilenceTimeout, MaxTurnDuration}` `:197-204`;
  `VoiceTurnDetector` `:281-289`; module wired into server bin at
  `crates/server/src/main.rs:60` (`#[allow(dead_code)]`).
- Acceptance clause "VAD probabilities plus STT partials produce a named
  end-of-utterance event from silence timeout plus minimum speech duration":
  min-speech accumulation/opening `:384-423,515-542`; silence hangover and
  `EndOfUtterance` emission `:462-513`; VAD ingestion `:353-376`; STT partial
  ingestion/replacement `:311-350`. Read-provable in tests:
  `crates/server/tests/voice_turn_detection.rs:50-124` (96 ms speech opens,
  128 ms silence emits `EndOfUtterance` with transcript/partials/seq/wall
  time), `:126-140` (short backchannel does not open).
- Acceptance clause "semantic-stop classification is explicitly deferred":
  `SEMANTIC_STOP_POLICY = "deferred"` `:33-34`; documented `:10-14`; carried
  on event `:229,255,577`; asserted in test `:76`.
- Acceptance clause "timers are bounded": config bounds/reject-not-clamp
  `:41-46,128-159`; hard max duration closes turn on speech `:434-446` and
  silence `:482-499`; bounded partial cap `:48,337-341`. Tests
  `:182-224` (timer bounds/config rejection + `MaxTurnDuration` forced close),
  `:226-261` (out-of-order VAD rejection + partial cap).
- Acceptance clause "neither mic/speaker devices nor LLM/TTS stages are
  required": module imports only audio-worker VAD types, serde, and
  `crate::jobs::determinism` (`:24-29`); no device/LLM/TTS calls in
  `:291-581`; test fixtures construct `VadFrameInput`/`SttPartial` directly
  (`tests/voice_turn_detection.rs:32-48,50-262`).
- Acceptance clause "Event records keep sequence and wall time but exclude
  them from replay hashes": `TurnEvent` fields `seq`/`wall_time_ms` `:214-217`;
  `compute_replay_hash` hashes only kind/turn_id/speech/silence/transcript/
  partials/reason/semantic_stop `:238-257`; `build_event` preserves seq/wall
  time `:545-579`; test `:143-179` asserts identical `turn_id`/`replay_hash`
  across different wall clocks and sequences while wall times differ.
- Change "reuse `determinism::stage_stream` for replay ids; exclude wall clock
  from the canonical key": `TURN_DETECTION_STAGE` `:31-32`; `stage_stream` call
  `:296`; `turn_id` drawn from `next_u64` `:522`; determinism API exists at
  `crates/server/src/determinism.rs:161,261-288`.
- Change "document backchannel false-trigger ceiling": module doc `:11-14`.
- Parallel/resource contract: per-test detector/fixture ownership
  `tests/voice_turn_detection.rs:1-5`; no shared statics/ports in implementation
  `:281-289`; no OS threads/timers to leak (state advances only from frame
  durations; drop drops struct state).
- Outcome claim: integration test suite does not duplicate sibling
  `voice_barge_in.rs`: confirmed; `voice_barge_in.rs` tests stage
  cancellation/event sink (`:88-279`) and implements no turn detector.
- Outcome owed commands now match Verification line verbatim (package names
  confirmed: `honkbox-audio-worker` in `crates/audio-worker/Cargo.toml:2`,
  `honkbox-server` in `crates/server/Cargo.toml:2`): three commands
  (`cargo test --locked -p honkbox-audio-worker`,
  `cargo test --locked -p honkbox-server --test voice_turn_detection`,
  `cargo fmt --all -- --check`); `bun run codegen:check` is not needed for this
  slice (no DTO/OpenAPI surface change). All three are run-dependent and
  remain unticked/unrun.
- Run-dependent / unverified by reads: compilation of the `#[path]` test
  harness and all assertions (Outcome states code/tests were never run);
  rustfmt status; clippy/warnings. No gate was run.
- Read-noted risk (not a stale claim): `ingest_partial` sets
  `self.last_partial_seq = Some(partial.seq)` (`:323`) before the
  `PartialsLimitExceeded` check (`:337-341`), so a rejected overflow partial
  still advances the sequence watermark. No test covers out-of-order STT
  partials, invalid VAD frame validation, invalid `speech_threshold`, or the
  silence-path `MaxTurnDuration` branch.

## Verified 2026-12-18 (reviewer gates, branch `lane/wave4-2026-12-18`)

Worktree `/home/flak/git-ai/honkbox/tree/lane-wave4-2026-12-18`; `CARGO_TARGET_DIR=/tmp/honkbox/cargo`, flock-serialized on `/tmp/honkbox-cargo.lock`; `bun scripts/vendor-patches.ts sync` EXIT 0 first.

- `cargo fmt --all -- --check` EXIT 0 (clean).
- `cargo test --locked -p honkbox-audio-worker` EXIT 0: 39 passed; 0 failed; 0 ignored (doc-tests 0).
- `cargo test --locked -p honkbox-server --test voice_turn_detection` EXIT 0: 276 passed; 0 failed; 0 ignored. Includes `sustained_speech_and_silence_hangover_emit_named_end_of_utterance`, `brief_backchannel_below_min_speech_does_not_open_turn`, `replay_hash_and_turn_id_are_deterministic_and_exclude_wall_clock_and_seq`, and `bounded_timers_max_turn_duration_and_invalid_inputs_are_enforced`.
- All three ticket Verification commands passed; Status moved to `done`.
