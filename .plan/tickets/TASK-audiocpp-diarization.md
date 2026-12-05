# TASK: audio.cpp speaker diarization

Status: in-progress
Priority: P3
Epic: epic-voice-identity
Owner: feat/p3-comfy-media

Acceptance: a diarization surface (speakers × time spans over an uploaded transcript/audio job) backed by an audio.cpp diarization family (Sortformer v2.1 multilingual candidate), capability-gated (`features.audio_cpp.diarization`), closing TASK-diarization-spike.
Verification: `cargo test --locked -p honkbox-server`, `bun run test:server`, `bun run codegen:check`; a fixture WAV with ≥2 speakers returns time-bounded speaker spans; absent-family builds return the named unsupported error, never a silent empty result.
Links: `.tmp/research/ReviewedAudioCpp.md` §1, §5, §8; `.plan/tickets/TASK-diarization-spike.md`; `.plan/tickets/TASK-audiocpp-stt-provider.md`
Resources: one local Sortformer GGUF fixture; per-test synthetic multi-speaker WAVs; resample-to-16k via the existing resampler

## Change

- Gated on `TASK-audiocpp-stt-provider.md`; the diarization model loads
  through the same audio.cpp session machinery (family `sortformer_diar_v2`).
- New endpoint or job kind per TASK-diarization-spike's decided shape; spans
  in output-sample time offset across chunks (upstream result semantics),
  converted to seconds server-side.
- Capability flag lives inside the `audio_cpp` feature block from
  TASK-audiocpp-capabilities; honest absence for builds that did not compile
  the family.

## Acceptance detail

Spans are non-overlapping per speaker, cover only detected speech, and are
reported with speaker labels consistent with any speaker-tagged ASR path
later; the capability gate and the 400 path are contract-tested.

## Outcome

written, UNVERIFIED (no build/test by operator order).

- Shape decided on the lane (the spike ticket records none): a synchronous
  `POST /v1/audio/diarize`, not a job kind. Multipart `file` with the
  transcriptions conventions; `model` and `response_format` are refused as
  foreign fields by named 400s (`language` is ignored by the shared parser).
- `crates/audio-worker/src/audiocpp_diar.rs`: `AudioCppDiar::load` (family
  checked against the engine registry before load), `diarize(pcm, rate)`,
  always-compiled probe `AUDIOCPP_DIAR_COMPILED` / `AUDIOCPP_DIAR_FAMILIES`
  and the named refusal. Spans: upstream sample offsets at 16 kHz become
  milliseconds, sorted by start, inverted or unlabelled spans dropped, a
  speaker's overlapping spans cut back so no speaker speaks twice at one
  instant.
- Features: worker `audio-cpp-sortformer-diar-v2`, server
  `audio-cpp-diarization` (= `audio-cpp` + that family). Not in `release`.
- Capability: `features.audio_cpp.diarization` (family list from the worker
  table). `AudioCppCapabilities` gained a field, so `packages/web-ui/src/gen/`
  needs regeneration; `capabilities.test.ts` and the server capability
  assertions were updated to the new shape in the same commit.
- Model source: `HONKBOX_AUDIOCPP_DIAR_MODEL` (path to a
  `sortformer_diar_v2` GGUF), loaded once per process. No CLI flag and no
  catalog slug yet.
- `run_offline` on `Backend::Cpu`, mirroring the STT provider. Upstream
  session length for long audio (`sortformer_diar.session_len_sec`) is not
  set: an upload longer than the engine default may be truncated.
- `TASK-diarization-spike` is not closed by this ticket: no real Sortformer
  run has been made.

Finalization: `cargo test --locked -p honkbox-audio-worker`,
`cargo test --locked -p honkbox-server --test capabilities --test audio`,
`cargo test --locked -p honkbox-server --features audio-cpp-diarization --test audio`
(`diarize_without_a_model_path_is_a_named_503`;
`live_diarize_returns_speaker_spans` is `#[ignore]` and needs
`HONKBOX_AUDIOCPP_DIAR_MODEL` + `HONKBOX_AUDIOCPP_DIAR_WAV`), `bun run codegen`,
`bun run codegen:check`, `bun run test`, scoped clippy.

Known risks: the route module is compiled in every build, so the default
feature set only reaches the 501 path; the 503 and 200 paths exist only
under the feature and have never run. Standalone `rustfmt` cannot check the
two test files (path includes), so their formatting is unconfirmed. `lib.rs`
mod lines will conflict with the TTS lane at merge.

