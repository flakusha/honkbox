# TASK: Stage-granular voice barge-in contract

Status: in-progress
Priority: P1
Epic: epic-audio-streaming
Owner: p1-lane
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

## Outcome

written, UNVERIFIED (no build/test by operator order)

- `crates/server/src/voice_barge_in.rs`: one barge-in decision
  (`VoiceTurn::on_user_speech`) over VAD speech duration and the current TTS
  playback state. Sustained speech during playback marks the TTS and LLM
  stage tokens (`StageTokens`, one flag per stage — there is no whole-job
  token) and emits named `stage_cancelled` records; speech before playback
  cancels LLM only, after generation finished TTS only. STT partials
  (`stt_prefix`) are never cleared and the STT token can never be marked.
  A later stage never starts after an earlier one lost its token.
- Backchannel policy: speech under the 250 ms sustain threshold cancels
  nothing and increments a `backchannels` counter (false-trigger candidates
  of an energy-only gate); no semantic classification is claimed.
- Envelope: `VoiceEvent` in `crates/api-types/src/api/voice.rs` — one fixed
  bounded shape carrying `barge_in_decision`, `stage_cancelled`, and the
  new `played_audio` record with `played_from_ms` / `played_to_ms` / `chunk`
  and `aec_required: true` (consumer AEC is required; server-side echo
  removal is not provided). `BoundedEventSink` keeps the newest N events and
  counts evictions.
- Tests written, UNRUN: `crates/server/tests/voice_barge_in.rs` (8 tests;
  STT and TTS stages run over the landed `StubStt` / `StubTts`).

Finalization commands:

- `cargo test --locked -p honkbox-server --test voice_barge_in`
- `cargo clippy --workspace --all-targets -- -D warnings`
- `bun run codegen` then `bun run codegen:check`

Known risks / gaps:

- No realtime transport exists yet (`TASK-realtime-envelope-contract` is
  still proposed), so this is a shadow harness: the module is declared in
  `main.rs` under `allow(dead_code)` like `prompt_layout.rs`, and the
  `--test realtime_events` target named in Verification does not exist.
- The LLM stage is exercised through its cancel token only; the landed
  `StubLlm` body is not driven by the contract test.
- `packages/web-ui/src/gen/` untouched (codegen owed at finalization).

git issue: 2241053
