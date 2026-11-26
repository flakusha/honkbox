# TASK: Voice turn detection composition

Status: proposed
Priority: P1
Epic: epic-audio-streaming
Owner: unassigned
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
