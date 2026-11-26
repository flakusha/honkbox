# TASK: Stage-granular voice barge-in contract

Status: proposed
Priority: P1
Epic: epic-audio-streaming
Owner: unassigned
Acceptance: sustained user speech during TTS cancels TTS synthesis and the LLM
generation but keeps STT partials as the next-turn prefix; short backchannel
blips do not cancel; played-audio timestamps are published for consumer AEC;
stage-level cancel events are observable and no whole-job kill is used.
Verification: `cargo test --locked -p honkbox-server --test voice_barge_in`;
`cargo test --locked -p honkbox-server --test realtime_events`;
`bun run codegen:check`; `bun run check`
Links: `.tmp/research/realtime-voice-pipeline-2026-11-26.md` §§2, 4;
`TASK-cancel-checkpoint-taxonomy.md`; `TASK-realtime-envelope-contract.md`;
`TASK-voice-turn-detection.md`
Resources: stub stream stages and event sink; no mic/speaker, model, GPU, fixed
port, or process-global cancel state

## Change

- Add one barge-in decision over VAD duration and current TTS playback state;
  emit a named cancel to TTS and LLM only, preserving the STT turn prefix.
- Add played-audio timestamps to the existing envelope; state that consumer AEC
  is required and server-side echo removal is not provided.
- Record the decision and stage cancellations in the same bounded event shape;
  count false triggers instead of claiming semantic classification.

## Parallel/resource contract

Each test owns its stream, event sink, and timers. No shared cancel token,
fixed port, or test-order dependence; teardown flushes all pending events.

## Non-goals

No acoustic echo cancellation, browser-direct microphone socket, semantic
interruption model, voice cloning, or full-duplex audio transport.

git issue: 2241053
