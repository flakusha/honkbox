# TASK: Streaming STT run observability — window plan summary + exit reasons

Status: done
Priority: P2
Epic: epic-audio-streaming
Owner: unassigned
Acceptance: `POST /v1/audio/transcriptions?stream=true` runs become reportable via pure helpers (window-plan summary + exit-reason enum) and one structured `tracing` event per run; zero wire/DTO change; the mislabeled admission-wait route label in the stream handler is fixed.
Verification: unit tests in the existing `stream_tests.rs` module (`#[cfg(test)] #[path = "audio_transcriptions/stream_tests.rs"]`), `cargo test --locked -p honkbox-server` scoped, `cargo check --locked -p honkbox-server` default (`audio-vad`-off) build compiles, clippy `-D warnings` scoped.
Links: `FEAT-streaming-stt.md`; `.tmp/intercom/RESEARCH-audio-inference-integration-2026-12-20.md` §2.3, §4 (items 1-2), §5; `crates/server/src/routes/audio_transcriptions.rs`
Resources: none new — deterministic fixtures in runner tmp, no model downloads

## Context

Streaming STT chunks uploads into bounded windows (window 5000ms, total
60000ms, max 2048 frames, channel cap 8, deadline 90s;
`audio_transcriptions.rs:363-377`). Windowing is either VAD-bounded speech
spans (feature `audio-vad` + `HONKBOX_VAD_MODEL` loaded and yielding speech)
or fixed windows, with a fallback chain (`fixed_windows`/`vad_windows`/
`stream_windows`, `audio_transcriptions.rs:402-451`). The execution loop
(`audio_transcriptions.rs:549-614`) has three silent exits that are
indistinguishable today: cancel/deadline share one `break` (:561-563, the
reason is not even recorded locally), transcribe error early-return
(:566-579), and client-disconnect early-return (:593-598). There is no
window count, no VAD-vs-fixed visibility, and no exit-reason record — grep
for `window_plan|ExitReason|exit_reason|StreamSummary|vad_fallback|
windows_total` over the file returns nothing. The admission-wait metric in
the stream handler is also mislabeled: `audio_transcriptions.rs:526` calls
`note_audio_admission_wait("/v1/audio/diarize", …)` inside the
transcriptions stream route.

Note: wave23 lanes C1 (`audio-stt-stream-observability`) and C2
(`audiocpp-thread-knob`) are implementing the corresponding code changes
concurrently in worktree `tree/wave23-2026-12-20` (branch
`wave23-2026-12-20`), uncommitted, with checks on operator hold. This
ticket tracks that work.

## Change

- Pure helpers only, no wire change: a small `StreamWindowPlan` /
  window-plan summary (window count, window_ms, VAD-vs-fixed source) and a
  `StreamExitReason` enum (`Completed | Cancelled | Deadline |
  ClientDisconnected | TranscribeError`). `TranscriptionStreamEvent`
  (`crates/api-types/src/api/audio.rs`) stays untouched; observability is
  `tracing` only.
- The blocking execution loop records which exit was taken and emits one
  structured `tracing` event per stream run: window count planned/executed,
  window_ms, VAD-vs-fixed source, exit reason. Existing SSE frames stay
  byte-identical.
- Fix the mislabeled metric: the stream handler's admission-wait label
  becomes the transcriptions path (verify what sibling routes pass, e.g.
  the diarize route, and match each route's own path string).

## Non-goals

- No SSE frame/DTO change and no window-policy change.
- No decoder-state reuse across windows (each window remains a fresh
  `transcribe()`).

## Acceptance criteria

- [x] Each exit path (cancel, deadline, client disconnect, transcribe
  error, completed) is classified as a distinct `StreamExitReason` and
  observable in the per-run tracing event.
- [x] The per-run event carries: windows planned, windows executed,
  window_ms, VAD-vs-fixed source, exit reason.
- [x] Existing SSE frames are byte-identical before/after.
- [x] Admission-wait metric in the stream route uses the route's own path
  label, not `/v1/audio/diarize`.
- [x] Unit tests in `stream_tests.rs` cover fixed vs VAD-source window
  planning and each exit classification.
- [x] Default `audio-vad`-off build compiles (all VAD code stays behind
  `#[cfg(feature = "audio-vad")]`).

## Outcome

Verified 2026-12-23 (ironout-docs, `tree/ironout-2026-12-23`): code
landed on this branch. `StreamExitReason`
(`Completed|Cancelled|Deadline|ClientDisconnected|TranscribeError`) and
`stream_exit_on_break` at
`crates/server/src/routes/audio_transcriptions.rs:391-408`;
`StreamWindowPlan`/`note_stream_exit` at `:424-466`; exit recording and
per-run event at `:642-702`; admission-wait label is the route's own
`/v1/audio/transcriptions` at `:609-612`. No wire/DTO change
(`TranscriptionStreamEvent` untouched). Tests at
`crates/server/src/routes/audio_transcriptions/stream_tests.rs:61-106`
cover fixed/VAD plans, cancel-vs-deadline, and all five distinct exit
outcomes. Verified by reading the code; no new test run. The
`audio-vad`-off build box rests on unchanged feature gating and CI,
not on a run in this docs-only lane (no cargo run).
