# FEAT: Streaming STT with SSE partials

Status: done (2026-11-20, audio-vad/streaming-STT lane)
Priority: P1
Epic: epic-audio-streaming
Owner: unassigned
Acceptance: partial transcripts stream over SSE for bounded audio windows, with a registered `JobKind`, cooperative cancel, and bounded `kind` metrics.
Verification: `cargo test --locked -p honkbox-server`, `bun run test:server`, `bun run codegen:check`
Links: `.tmp/research/ReviewedSupport-Audio.md` §Expansion table; whisper.cpp stream example
Resources: per-test SSE connections on assigned ports; per-test audio chunks; no shared GPU lease

## Change

- Depends on `TASK-audio-vad-surface.md`.
- Acquire `admission::acquire()` and hold a bounded residency lease for the
  stream; release on disconnect, cancel, or timeout.
- Register a `JobKind`, emit partial/final events, and cap window length and
  total duration. Keep file-only `/v1/audio/transcriptions` unchanged.

## Acceptance detail

One client cannot starve the slot; cancel stops the stream and releases the
lease; SSE frames are ordered and bounded.

## Verified (wave23-research-writeback, 2026-12-20 — base master d816e633)

Research-map pointers only (`.tmp/intercom/RESEARCH-audio-inference-integration-2026-12-20.md`), not gate results — a map, not a measurement; nothing was run for this appendix.
- Streaming shape today (map §2.3, map lines 49-53): SSE only on `?stream=true` (`audio_transcriptions.rs:76-83`); bounds window 5000ms/total 60000ms/max 2048 frames/channel 8/deadline 90s (`audio_transcriptions.rs:323-337`); one Llm lease + one interruptible job spanning the stream, sequential per-window `spawn_blocking` (`audio_transcriptions.rs:519-620`).
- Correctness caveat (map §2.3 map line 52 and §5 map line 104): streaming windows are independent `transcribe()` calls with no incremental decoder-state carryover, so window boundaries can affect output quality; cancel/deadline stop at window boundaries only.
- Map §4 item 1 (map line 97) proposes recording window count, window_ms, VAD-vs-fixed fallback, and cancel/deadline exits as the smallest next evidence slice; wave23 lane C1 is implementing that observability, ticket `TASK-stt-streaming-run-observability`.
