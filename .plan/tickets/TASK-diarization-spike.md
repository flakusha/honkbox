# TASK: Diarization spike (sherpa-onnx)

Status: in-progress
Priority: P2
Epic: epic-voice-identity
Owner: spike2-lane (epic-voice-identity)
Acceptance: one local sherpa-onnx fixture produces speaker/time-range JSON in the job bundle for a bounded audio sample; no OpenAI DTO field is added.
Verification: `bun run test:server`, `bun run lint:rs`, `bun run deny`
Links: `.tmp/research/ReviewedExpansion-VoiceIdentity.md` §Diarization landscape
Resources: per-test audio/model fixture dirs; no shared ONNX session; no CI downloads

## Gates owed

- `bun run test:server` — workspace-level server test gate; not run by this
  lane (no server code changed; workspace-wide gates are out of lane scope).
- `bun run lint:rs` — workspace-wide clippy; scoped
  `cargo clippy -p honkbox-external-tools --all-targets -- -D warnings`
  exit 0 on the final code instead.
- `bun run deny` — advisory gate, no dependency change in this slice.
- Live sherpa-onnx adapter round trip (`#[ignore]`d
  `live_adapter_round_trip`) — no adapter binary or segmentation model
  exists on this box; the fixture slice uses a fake adapter binary only.

## Spike slice (2026-12-11, branch feat/diarization-spike-2026-12-11)

- Adapter contract landed in `crates/external-tools/src/sherpa_diar.rs`:
  supervised external adapter (operator binary via `HONKBOX_SHERPA_DIAR`,
  never linked, never downloaded), exact argv (`--config <cfg> --wav <wav>`),
  speaker/time-range JSON parser (ms conversion, ordering, clamped
  confidence), config sha256 identity, and the
  `diarization.sidecar.json` transcript sidecar (`diarization-sidecar/v1`)
  carrying model version + config hash. No OpenAI DTO field added.
- Fixture-backed tests: fake adapter binary, 8 pass / 0 fail / 1 ignored;
  the ignored test is the live round trip.
- Honest scope: the master diarization path is the in-process audio.cpp
  Sortformer family (TASK-audiocpp-diarization, `POST /v1/audio/diarize`);
  this ticket is the sherpa-onnx external-adapter seam only. Verdict: the
  external-adapter slice is viable and stays out of the workspace; promoting
  it beyond a spike (server wiring, job-bundle attachment) should wait for
  FEAT-streaming-stt + TASK-audio-vad-surface and a real sherpa-onnx smoke.

## Change

- Depends on `FEAT-streaming-stt.md` + `TASK-audio-vad-surface.md`.
- Run sherpa-onnx as an external adapter via `epic-external-tools`; keep
  onnxruntime/Python out of the Rust workspace.
- Write speaker/time annotations into the transcript sidecar with model version
  and config hash; no new wire field without a version bump.

## Acceptance detail

Output is local, replayable, and structurally verifiable; no cloud fallback,
no speaker identity database, and no realtime parity in this ticket.
