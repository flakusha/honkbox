# TASK: Voice turn detection composition

Status: in-progress
Priority: P1
Epic: epic-audio-streaming
Owner: surfaces-lane
Acceptance: VAD probabilities plus STT partials produce a named
end-of-utterance event from silence timeout plus minimum speech duration;
semantic-stop classification is explicitly deferred, timers are bounded, and
neither mic/speaker devices nor LLM/TTS stages are required. Event records keep
sequence and wall time but exclude them from replay hashes.
Verification: `cargo test --locked -p honkbox-server --test voice_turn_detection`;
`cargo test --locked -p honkbox-audio-worker`; `bun run codegen:check`;
`bun run check`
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

written, UNVERIFIED (no build/test by operator order).

- Added portable `VadFrameDecision` and `VAD_SPEECH_THRESHOLD` in `crates/audio-worker/src/lib.rs` (no `ort` dependency) with validation tests in `crates/audio-worker/src/tests.rs`.
- Added `crates/server/src/voice_turn_detection.rs` (`VoiceTurnDetector`, `TurnDetectorConfig`, `TurnEvent`, `TurnEventKind::{TurnStarted, EndOfUtterance}`, `EndOfUtteranceReason::{SilenceTimeout, MaxTurnDuration}`, `TurnDetectorError`): enforces minimum sustained speech (`min_speech_ms`), bounded silence hangover (`silence_timeout_ms`), hard turn duration cap (`max_turn_duration_ms`), bounded partial count (`MAX_PARTIALS_PER_TURN`), monotonic sequence validation, deterministic `turn_id` via `jobs::determinism::stage_stream`, and canonical `replay_hash` excluding `seq` and `wall_time_ms` while preserving both on event records. Semantic-stop classification is explicitly marked `deferred` and backchannel false-trigger ceiling is documented.
- Added isolated integration test suite `crates/server/tests/voice_turn_detection.rs` (does not duplicate sibling `voice_barge_in.rs`).
- Finalization commands owed: `cargo test --locked -p honkbox-audio-worker`, `cargo test --locked -p honkbox-server --test voice_turn_detection`, `bun run codegen:check`, `bun run check`.
- Known risks: code and tests were formatted with `rustfmt --edition 2024` only and are UNRUN.
