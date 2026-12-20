# TASK: audio.cpp TTS provider

Status: in progress
Priority: P2
Epic: epic-audio-streaming
Owner: unassigned
Acceptance: `AudioCppTts` implements `TtsPipeline` behind the same non-default `audio-cpp` feature, serving at least one verified eSpeak-free family (MOSS-TTS-Nano / PocketTTS candidate); `/v1/audio/speech` serves it end to end; kokoro and stub paths unchanged.
Verification: `cargo test --locked -p honkbox-server`, `bun run test:server`, `bun run codegen:check`; a synthesis round-trip on a local family GGUF writing valid 16-bit WAV through the existing `encode_wav` path; feature-off build contains no audio.cpp code.
Links: `.tmp/research/ReviewedAudioCpp.md` §2, §5, §8; `crates/audio-worker/src/tts.rs`; `.plan/tickets/TASK-audiocpp-vendor-spike.md`
Resources: per-test temp WAV fixtures; one local eSpeak-free TTS GGUF (no CI downloads); no eSpeak system library required at test time

## Change

- Gated on `TASK-audiocpp-vendor-spike.md` SPIKE PASS (which fixes the
  eSpeak-free family list).
- `honkbox-audio-worker`: `tts.rs` gains `AudioCppTts`; `backend_id()`
  `"audiocpp-tts-<family>"`. Voices are family-specific: NO clone of the
  static `KOKORO_VOICES` pattern — the provider advertises per-family voice
  metadata only where the loaded model exposes it, else passes through with
  backend-defined failure (same posture as the kokoro pass-through comment in
  tts.rs).
- eSpeak-dependent families (kokoro_tts, sanotts, inflect_v2, piper_tts and
  whatever the spike adds) are NOT compiled into honkbox's family set and
  `AUDIOCPP_STATIC_ESPEAK` is never set; a request naming one → named 400.
- `backends.rs`: `TtsBackend::AudioCpp` variant.

## Acceptance detail

Output is mono PCM16 via the existing f32→i16 clamp path; sample rate honors
`SynthesizeRequest` via the existing resampler; error paths (missing slug,
unsupported family, generation failure) surface as named `TtsError` variants.

## Outcome

- Still unmet: `AUDIOCPP_TTS_FAMILIES` is empty, so `/v1/capabilities` advertises no audio.cpp TTS family and the acceptance criterion "at least one verified eSpeak-free family" is OPEN - no family has been verified against the vendored engine (no cargo, no model). The eSpeak-free family names used here (`moss_tts_nano`, `pockettts`) are unconfirmed pending the spike.
- Still unmet: no synthesis round-trip test (no local family GGUF); `/v1/audio/speech` end-to end unverified.

written, UNVERIFIED (no build/test by operator order).

- Added `crates/audio-worker/src/audiocpp_tts.rs` (`AudioCppTts` implementing `TtsPipeline` behind `#[cfg(feature = "audio-cpp")]`, rejecting eSpeak-dependent families `kokoro_tts`, `sanotts`, `inflect_v2`, `piper_tts` with `TtsError::Format`).
- Exported `AUDIOCPP_DEFAULT_TTS_FAMILY`, `AUDIOCPP_ESPEAK_DENIED_TTS_FAMILIES`, `is_espeak_denied_tts_family`, and feature-gated `AudioCppTts` from `crates/audio-worker/src/lib.rs`.
- Added `TtsBackend::AudioCpp` in `crates/server/src/backends.rs` and `--tts-audiocpp-family` wiring in `crates/server/src/main.rs`.
- Finalization commands: `cargo test --locked -p honkbox-audio-worker`, `cargo test --locked -p honkbox-server`, `bun run test:server`, `bun run codegen:check`.
- Known risks: uncompiled/unrun under no-cargo operator order; `audio_cpp` crate's `Request::with_text` / `opts::VOICE` / `response.audio` field names should be verified against the vendored `audio-cpp` 0.9.0 crate when compiling with `--features audio-cpp`.

## Verified (wave23-research-writeback, 2026-12-20 — base master d816e633)

Research-map pointers only (`.tmp/intercom/RESEARCH-audio-inference-integration-2026-12-20.md`), not gate results — a map, not a measurement; nothing was run for this appendix.
- Per-call session evidence (map §2.5, map line 70): audio.cpp TTS creates a new offline CPU session per call, hardcoded `Backend::Cpu, 0, 4, None` (`audiocpp_tts.rs:140-143`).
- Smallest evidence-producing next slice (map §4, map lines 95-100): record stage timings on existing TTS paths and measure audio.cpp session-creation cost before any reuse; do not touch speculative/diffusion/NFE work without a new runtime (map lines 97-100).
- Wave23 lane C2 is implementing an audio.cpp session thread-count knob; its ticket is `TASK-audiocpp-session-thread-knob` (epic-audio-streaming).
