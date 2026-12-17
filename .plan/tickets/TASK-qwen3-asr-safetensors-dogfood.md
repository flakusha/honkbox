<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: Qwen3-ASR safetensors STT dogfood

<!-- markdownlint-disable MD013 MD034 -->

Status: done (dogfooded on master 2026-12-17; audio-cpp link fixed by d032e61c)
Priority: P1
Epic: epic-audio-streaming
Owner: unassigned
Acceptance: `honkbox-server` built with `--features audio-cpp` discovers the on-box `Qwen3-ASR-1.7B-hf` safetensors package as `kind: stt`, and both `POST /v1/audio/transcriptions` and the CLI `transcribe` return a real transcript for the Kokoro-synthesized "CLI synthesis check." sample WAV with `--stt-backend audio-cpp --stt-audiocpp-family qwen3_asr`.
Verification: `cargo fmt -p honkbox-server -- --check` 0; `cargo build --locked -p honkbox-server --features audio-cpp` 0; `cargo clippy --locked -p honkbox-server --features audio-cpp -- -D warnings` 0; `cargo test --locked -p honkbox-registry` 134 passed; `cargo test --locked -p honkbox-audio-worker --features audio-cpp,audio-cpp-qwen3-asr` 42 passed/1 ignored; live CLI and multipart HTTP transcription against `~/git-ai/ai-models/Data/Models/asr/Qwen3-ASR-1.7B-hf/`.
Links: `.tmp/intercom/LANE-qwen-asr-safetensors-2026-12-16.md`, `.tmp/intercom/PLAN-dogfood-next-items-2026-12-16.md` (P0), `.tmp/intercom/PLAN-dogfood-e2e-modalities-2026-12-16.md` (§4), `crates/registry/src/lib.rs`, `crates/audio-worker/src/audiocpp.rs`, `crates/server/src/backends.rs`, `crates/server/src/main.rs`, `TASK-audiocpp-stt-provider.md`, `TASK-task-stt-nextgen-provider-order.md`, `TASK-audiocpp-capabilities.md`
Sources: `.tmp/intercom/RECONCILE-intercom-research-2026-12-16.md` (row 5, rank 2)
Resources: one local safetensors ASR package already on the box (no download); `audio-cpp` feature build (vendored audio.cpp); one short known sample WAV; GPU/CPU per audio.cpp backend.

## Context

- Discovery on master: `honkbox models show --json` lists `comfy:asr/Qwen3-ASR-1.7B-hf/model.safetensors` as `kind: stt`, path `/home/flak/git-ai/ai-models/Data/Models/asr/Qwen3-ASR-1.7B-hf/model.safetensors` (4,076,193,080 B, 707 tensors, BF16). The registry change from `feat/qwen-asr-safetensors-2026-12-16` is on master as `8e832e30`.
- Build: `CARGO_TARGET_DIR=/tmp/cargo-honkbox cargo build --locked -p honkbox-server --features audio-cpp` exit 0 on master `685e3635` (the earlier duplicate-ggml link blocker is fixed by `d032e61c audio-cpp-sys: merge capi object into localized ggml blob`).
- CLI fix in this ticket: `transcribe()` left the registry scan empty for `--stt-backend audio-cpp` and then resolved the slug against it, so the CLI always exited `error: unknown model`. It now scans for every file backend (`crates/server/src/main.rs`).
- CLI dogfood: run from a cwd containing `model_specs/qwen3_asr.json` (audio.cpp discovers specs upward from cwd or beside the model; the vendor tree has them under `vendor/audio-cpp-sys-0.9.0/audio.cpp/model_specs`). `honkbox transcribe --model 'comfy:asr/Qwen3-ASR-1.7B-hf/model.safetensors' --input .tmp/kokoro-cli.wav --stt-backend audio-cpp --stt-audiocpp-family qwen3_asr` exit 0: `{"backend_id":"audiocpp-stt:qwen3_asr","text":"CLI synthesis check.","segments":[{"start_ms":0,"end_ms":2050,"text":"CLI synthesis check."}],"millis":4598}`.
- HTTP dogfood: `honkbox serve --stt-backend audio-cpp --stt-audiocpp-family qwen3_asr --stt-model <slug>`; multipart `POST /v1/audio/transcriptions` with `file=.tmp/kokoro-cli.wav` and `model=<slug>` returned HTTP 200 `{"text":"CLI synthesis check."}`.
- Sample WAV: `.tmp/kokoro-cli.wav`, RIFF PCM16 mono 24000 Hz, synthesized by Kokoro TTS with the text "CLI synthesis check."; both paths returned exactly that sentence.
- `cargo clippy --all-targets` is 101 on a pre-existing server test compile error (`crates/server/src/downloads/options/tests.rs` references missing `validate_request_token`), unrelated to this change; the bin clippy is clean.

## Scope

- Port/confirm the registry safetensors STT detection (already on master as `8e832e30`).
- Make the audio-cpp CLI path resolve its model and dogfood the CLI and HTTP transcription paths.
- Record evidence and close the ticket on master.

## Acceptance criteria

- [x] `cargo build --locked -p honkbox-server --features audio-cpp` succeeds.
- [x] The safetensors package is discovered as `kind: stt` (slug `comfy:asr/Qwen3-ASR-1.7B-hf/model.safetensors`).
- [x] Multipart `POST /v1/audio/transcriptions` returns a non-empty transcript (HTTP 200, `{"text":"CLI synthesis check."}`).
- [x] CLI `transcribe` path works (`audiocpp-stt:qwen3_asr`, same text).
- [x] Scoped fmt/tests/clippy recorded with exit codes (registry 134 passed; audio-worker 42 passed/1 ignored; server bin clippy 0; `--all-targets` blocked by pre-existing test compile error).
- [x] Work landed on master (no branch left to finalize).

## Non-goals

- Generic Whisper/audio-cpp STT (blocked on a whisper ggml/ASR GGUF model).
- Streaming STT (`TASK-audiocpp-streaming-stt.md`).
- Packaging `model_specs/` beside the binary (runtime note above; separate concern).


git issue: a0bc937
