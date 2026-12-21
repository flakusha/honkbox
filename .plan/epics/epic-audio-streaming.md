# EPIC: Audio streaming and quality

Status: in progress
Priority: P1
Owner: unassigned
Research: `.tmp/research/media-masters-audio-video-2026-11-25.md`,
`.tmp/research/media-audio-normalization-and-cleanup-2026-11-24.md`,
`.tmp/research/next-tickets-implementation-plan-2026-11-22.md`,
`.tmp/research/realtime-voice-pipeline-2026-11-26.md`

## Scope

The core bounded-streaming lane is landed: `/v1/audio/transcriptions?stream=true`
emits ordered SSE partial/final frames over bounded windows, optional Silero VAD
chunks speech, and the audio worker uses a fixed-tap Lanczos-windowed sinc
resampler. File-only transcription and WAV/FLAC/Opus speech output remain
available. This is bounded whole-upload processing, not socket-driven realtime
ASR.

Remaining work is the optional audio.cpp provider/streaming expansion, an
explicit VAD consolidation decision, and durable audio master/derived manifests
owned by `FEAT-media-master-and-derived-artifacts.md` in `epic-output-formats`.
No audio normalization, cleanup or loudness processing is currently implemented;
any future processing must be opt-in and measured.

## Tickets

### Landed core lane

- `TASK-audio-vad-surface.md` — done: optional `audio-worker/vad` forwarded and consumed by streaming STT; no standalone VAD route.
- `FEAT-streaming-stt.md` — done: bounded SSE windows, registry job, cooperative cancel and kind-labeled metrics.
- `TASK-audio-resampler-quality.md` — done: windowed-sinc resampler with fixed DC normalization and 8k→16k/44.1k→16k coverage.
- `TASK-audio-voices-loaded-backend-truth.md` — done 2026-11-22: `/v1/audio/voices` reflects the loaded TTS backend.
- `TASK-audiocpp-vendor-spike.md` — done: offline/linkage spike passed.
- `TASK-audiocpp-stt-provider.md` — done at worker/CLI seam; capability advertisement split to `TASK-audiocpp-capabilities.md`.
- `TASK-audiocpp-capabilities.md` — done: feature/family advertisement is compile-probe truth.
- `FEAT-audio-cpp-lib-source-selection.md` — done 2026-12-06: fail-closed `HONKBOX_AUDIO_LINK_SOURCE` selector (patch 1200).
- `TASK-audio-cpp-lib-source-verification.md` — in progress: narrow gate evidence still open.

### Remaining expansion

- `TASK-audiocpp-streaming-stt.md` — proposed P3: pull-based audio.cpp streaming sessions behind the existing SSE contract.
- `TASK-audiocpp-tts-provider.md` — in progress (P2): verified eSpeak-free audio.cpp TTS family.
- `TASK-audiocpp-vad-decision.md` — proposed P3: retain `ort` Silero or migrate to bundled audio.cpp Silero with identical feature semantics.

- `TASK-voice-turn-detection.md` — done: silence + semantic-stop
  composition over VAD/STT partials.
- `TASK-voice-pipeline-admission.md` — in progress (P1): joint STT+LLM+TTS demand
  before first frame.
- `TASK-voice-barge-in-contract.md` — in progress (P1): stage-granular barge-in
  cancel with backchannel policy.
- `FEAT-media-master-and-derived-artifacts.md` — in progress (P1) in `epic-output-formats`: durable PCM16/WAV master, derived final and deterministic audio metadata.

## Acceptance

Landed streaming jobs use the same admission, lease, cancel and kind-labeled
metrics as chat/image; VAD is not a standalone toy route; resampler tests cover
8k→16k and 44.1k→16k with no aliasing regression. Current hard bounds remain
5 s windows, 60 s total, 2048 frames, an 8-frame channel and a 90 s deadline.
Future audio.cpp streaming must preserve those bounds and release residency on
cancel, disconnect, timeout and failure. Durable audio records must state exact
PCM16 layout/rate/sample count and never claim loudness normalization without a
measured method and explicit applied transform.

## Verification

`cargo test --locked -p honkbox-server`, `bun run test:server`, `bun run lint:rs`;
short local audio fixtures only. Feature-on audio.cpp tests remain opt-in and
use operator-supplied local models, never CI downloads.

## Non-goals

Diarization, voice cloning, WebSocket/socket-driven realtime parity, cloud
fallback, default FFmpeg/PyTorch/normalization dependencies, and silent audio
cleanup, gain changes, limiting or loudness correction.

## Verified (ompwave-d epic-rows, 2026-12-20 — base master f138a773dab54b47065c571e2f35a2e1df316bb0)

- docs reconciliation from ticket-header reads; no gates run.
- 5 child rows/lines updated to state each named ticket's actual `Status:` header (e.g. `— done:`, `— in progress:`, `— blocked:`, `— not started:`); row text otherwise verbatim.
- Every status taken from the ticket file's `Status:` header read in this worktree (`.plan/tickets/`); no ticket file, epic Status line, box, or priority was changed.
- No index regeneration (`plan:index`/`giwt sync`/`git issue` not run); generated `.plan` artifacts untouched.
