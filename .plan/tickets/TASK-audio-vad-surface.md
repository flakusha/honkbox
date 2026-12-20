# TASK: Surface Silero VAD

Status: done (2026-11-20, audio-vad/streaming-STT lane)
Priority: P1
Epic: epic-audio-streaming
Owner: unassigned
Acceptance: `audio-worker/vad` is forwarded from the server feature set and used by streaming STT chunking, not exposed as a standalone toy route.
Verification: `cargo test --locked -p honkbox-server`, `bun run test:server`, `bun run lint:rs`
Links: `.tmp/research/ReviewedSupport-Audio.md` §Expansion table; `audio-worker/Cargo.toml:8-11`
Resources: per-test audio fixture dirs; no shared `ort` session

## Change

- Forward `audio-worker/vad` in `crates/server/Cargo.toml`; keep it opt-in
  until `ort =2.0.0-rc.15` clears license/advisory gates.
- Expose VAD decisions internally to the STT chunker with bounded windows.
- Do not add a `/v1/audio/vad` endpoint; consumption is via streaming STT.

## Acceptance detail

A build without the feature has `audio.vad = false` in capabilities; a build
with it chunks speech without unbounded buffering.

## Follow-up

Turn detection (silence timeout plus semantic-stop composition) is owned by
`TASK-voice-turn-detection.md`; this ticket remains done for VAD-to-STT
chunking.

## Verified (wave23-research-writeback, 2026-12-20 — base master d816e633)

Research-map pointers only (`.tmp/intercom/RESEARCH-audio-inference-integration-2026-12-20.md`), not gate results — a map, not a measurement; nothing was run for this appendix.
- VAD surface today (map §2.4, map lines 57-61): Silero VAD is an optional non-default `vad` feature, ort session, 16k mono 512-sample windows, mutex-guarded (`vad.rs:1-59, 61-237`); consumed via streaming STT chunking, no standalone route (`audio_diarize.rs:35-143` is diarization).
- Streaming VAD behavior (map §2.3, map line 51): VAD-bounded spans when `vad` feature + `HONKBOX_VAD_MODEL` load and yield speech; otherwise fixed windows, including the speechless-VAD fallback (`audio_transcriptions.rs:372-451`).
- Map §4 item 2 (map line 98) proposes the fixed-5s vs VAD-window RTF/stability comparison as the smallest next evidence slice; map §5 (map line 108) notes the external-model dependency and fallback.
