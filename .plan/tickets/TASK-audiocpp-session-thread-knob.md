# TASK: audio.cpp session thread knob — shared `HONKBOX_AUDIOCPP_THREADS` resolver

Status: done
Priority: P2
Epic: epic-audio-streaming
Owner: unassigned
Acceptance: the three `create_task_session` callsites in `crates/audio-worker/src/{audiocpp,audiocpp_tts,audiocpp_diar}.rs` stop hardcoding the thread-count literal `4` and use one shared resolver reading `HONKBOX_AUDIOCPP_THREADS`; the knob is documented in `docs/guide/configuration.md`.
Verification: unit tests for the resolver, `cargo check --locked -p honkbox-audio-worker` default (`audio-cpp`-off) build compiles, feature-on scoped check, clippy `-D warnings` scoped.
Links: `TASK-audiocpp-stt-provider.md`; `TASK-audiocpp-tts-provider.md`; `.tmp/intercom/RESEARCH-audio-inference-integration-2026-12-20.md` §2.5, §4 (item 3), §5; `crates/audio-worker/src/audiocpp.rs:148`; `crates/audio-worker/src/audiocpp_tts.rs:120`; `crates/audio-worker/src/audiocpp_diar.rs:286`
Resources: none new — CPU only, no model downloads, no device access

## Context

Every audio.cpp task session is created offline on CPU with a hardcoded
thread literal `4`: `audiocpp.rs:148` (ASR), `audiocpp_tts.rs:120` (TTS) and
`audiocpp_diar.rs:286` (diarization), each reading
`create_task_session(TaskKind::…, RunMode::Offline, Backend::Cpu, 0, 4,
None)`. The research map flags this as a constraint
(`RESEARCH-audio-inference-integration-2026-12-20.md` §5, "engine sessions
hardcode `Backend::Cpu` and fixed thread arg `4`") and its §4 item 3 keeps
session reuse out of scope pending a creation-cost measurement. The house
pattern for env knobs is a direct `std::env` read behind a named const
(e.g. `VAD_MODEL_ENV: &str = "HONKBOX_VAD_MODEL"` +
`env::var_os`, `audio_transcriptions.rs:377,427`); there is no central
env-helper registry — follow that plain pattern, do not invent a config
struct. Docs target: the `HONKBOX_*` env-var section of
`docs/guide/configuration.md` (no `honkbox.example.toml` change — this knob
is env-only by design, and `audit:config-example` only checks top-level
`[section]` parity so a docs row cannot break it).

Note: wave23 lanes C1 (`audio-stt-stream-observability`) and C2
(`audiocpp-thread-knob`) are implementing the corresponding code changes
concurrently in worktree `tree/wave23-2026-12-20` (branch
`wave23-2026-12-20`), uncommitted, with checks on operator hold. This
ticket tracks that work.

## Change

- One shared resolver (e.g. `audiocpp_threads() -> usize`) in
  `honkbox-audio-worker`: env `HONKBOX_AUDIOCPP_THREADS` non-blank → parse
  as a positive usize; invalid/zero/negative text falls back with a
  `tracing::warn`, never a panic; blank/unset →
  `std::thread::available_parallelism()` clamped to a documented sane
  range (pick the clamp, document it, keep it deterministic in tests).
- All three `create_task_session` callsites use the resolver;
  `Backend::Cpu` and device `0` stay literal.
- `docs/guide/configuration.md` documents `HONKBOX_AUDIOCPP_THREADS` in
  the env section next to the existing `HONKBOX_*` knobs.
- Feature gating: `audiocpp*.rs` compile only under the `audio-cpp`
  feature; the resolver may live behind `#[cfg(feature = "audio-cpp")]` or
  be feature-independent, but the feature-off
  `cargo check -p honkbox-audio-worker` path must not regress.

## Non-goals

- No session reuse (see the research map's session-creation-cost probe, §4
  item 3 — a follow-up, explicitly not in scope here).
- No backend or device change; stays CPU.
- No config-file surface; no `honkbox.example.toml` change.

## Acceptance criteria

- [x] All three `create_task_session` callsites (`audiocpp.rs`,
  `audiocpp_tts.rs`, `audiocpp_diar.rs`) use the shared resolver; the
  literal `4` thread count is gone from all three.
- [x] Resolver unit tests cover: unset → clamped parallelism; blank →
  clamped; valid number → used; `0` → fallback + warn; junk text
  (`abc`) → fallback + warn, no panic; whitespace-padded value → trimmed
  and parsed; oversized value → clamped.
- [x] `docs/guide/configuration.md` has an env row for
  `HONKBOX_AUDIOCPP_THREADS`.
- [x] Default feature-off build (`cargo check -p honkbox-audio-worker`
  without `audio-cpp`) compiles.
- [x] Session-creation cost measurement is NOT in this ticket — it is
  referenced as a follow-up per the research map's probe step (§4 item 3).

## Outcome

Verified 2026-12-23 (ironout-docs, `tree/ironout-2026-12-23`): code
landed on this branch. Shared resolver `audiocpp_session_threads` plus
the pure core `resolve_session_threads`/`parse_session_threads`/
`clamp_session_threads` (clamp `[1, 16]`) at
`crates/audio-worker/src/audiocpp.rs:36,42-99`; all three callsites use
it (`audiocpp.rs:220`, `audiocpp_tts.rs:125`, `audiocpp_diar.rs:291`);
env row at `docs/guide/configuration.md:376`; resolver unit tests at
`audiocpp.rs:259-351`. Verified by reading the code and its tests; no
new test run. The two build/check boxes rest on unchanged feature
gating and CI, not on a run in this docs-only lane (no cargo run).
