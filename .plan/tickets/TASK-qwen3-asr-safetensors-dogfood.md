<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: Qwen3-ASR safetensors STT dogfood and branch finalize

<!-- markdownlint-disable MD013 MD034 -->

Status: blocked (audio-cpp link failure; branch rebased, not finalized)
Priority: P1
Epic: epic-audio-streaming
Owner: unassigned
Acceptance: `honkbox-server` built with `--features audio-cpp` discovers the on-box `Qwen3-ASR-1.7B-hf` safetensors package as `kind: stt`, `POST /v1/audio/transcriptions` returns a real transcript for a known sample WAV with `--stt-backend audio-cpp --stt-audiocpp-family qwen3_asr`, the evidence is recorded, and branch `feat/qwen-asr-safetensors-2026-12-16` is finalized onto master.
Verification: `cargo fmt --all -- --check`; `cargo build --locked -p honkbox-server --features audio-cpp`; `cargo test --locked -p honkbox-registry` and scoped `-p honkbox-audio-worker --features audio-cpp,audio-cpp-qwen3-asr`; `cargo clippy --locked -p honkbox-registry -p honkbox-audio-worker --features audio-cpp,audio-cpp-qwen3-asr --all-targets -- -D warnings`; live multipart transcription against `~/git-ai/ai-models/Data/Models/asr/Qwen3-ASR-1.7B-hf/`; `giwt finalize feat/qwen-asr-safetensors-2026-12-16 --merge-strategy rebase --force`.
Links: `.tmp/intercom/LANE-qwen-asr-safetensors-2026-12-16.md`, `.tmp/intercom/PLAN-dogfood-next-items-2026-12-16.md` (P0), `.tmp/intercom/PLAN-dogfood-e2e-modalities-2026-12-16.md` (§4), `crates/registry/src/lib.rs`, `crates/audio-worker/src/audiocpp.rs`, `crates/server/src/backends.rs`, `crates/server/src/main.rs`, `TASK-audiocpp-stt-provider.md`, `TASK-task-stt-nextgen-provider-order.md`, `TASK-audiocpp-capabilities.md`, `.tmp/intercom/FIXED-default-feature-link-2026-11-29.md`
Sources: `.tmp/intercom/RECONCILE-intercom-research-2026-12-16.md` (row 5, rank 2)
Resources: one local safetensors ASR package already on the box (no download); `audio-cpp` feature build (vendored audio.cpp); one short known sample WAV; GPU/CPU per audio.cpp backend.

## Context

- Branch was rebased onto master `66b9f9b6` on 2026-12-16 (now `ba9bacb0 feat(audio): detect qwen3-asr safetensors for audio-cpp stt`). The branch makes the registry discover audio.cpp Qwen3-ASR safetensors packages (`STT_EXTS` gains `safetensors`, qwen3-asr name heuristic, audio-tower tensor cascade, ComfyUI `stt|asr|speech` mapping) and lets `AudioCppStt::load` accept a package directory.
- The real model is present: `~/git-ai/ai-models/Data/Models/asr/Qwen3-ASR-1.7B-hf/` (`config.json`, `generation_config.json`, `model.safetensors`, processor/tokenizer files) under the default ComfyUI models dir.
- Dogfood attempt 2026-12-16 (worktree-local `target/` and `TMPDIR`, no `/tmp` target): `cargo build --locked -p honkbox-server --features audio-cpp` reaches the final link and fails with `rust-lld: error: duplicate symbol: ggml_backend_buft_name` (and many more `ggml_*`) between `libllama_cpp_sys_4-*.rlib` and `libaudio_cpp_sys-*.rlib`. This is the known multi-ggml static-link isolation problem, independent of this branch's code (see `.tmp/intercom/FIXED-default-feature-link-2026-11-29.md`).
- Scoped `cargo test -p honkbox-audio-worker --features audio-cpp,audio-cpp-qwen3-asr --no-run` also fails at link, with undefined `engine::io::json::Value::*` symbols referenced by `capi.o` inside the same audio rlib (audio.cpp ggml/engine localization is incomplete for this feature combination).
- `cargo test --locked -p honkbox-registry`: 133 passed / 0 failed in the rebased worktree.
- No transcription was run and the branch was NOT finalized.

## Scope

- Rebase/refresh the branch on master if needed; confirm the worktree is clean and only the intended files are staged.
- Build with `--features audio-cpp`, confirm discovery, and run the HTTP and CLI transcription paths with the qwen3_asr family.
- Record evidence in `.tmp/intercom/FIXED-dogfood-qwen-asr-<date>.md`: binary/features, commands, model path/slug, transcript text, exit/HTTP status, sample WAV identity.
- Run the scoped gates above, then finalize the branch with `giwt finalize`.

## Acceptance criteria

- [ ] `cargo build --locked -p honkbox-server --features audio-cpp` succeeds (blocked: duplicate ggml symbols at link).
- [ ] The safetensors package is discovered as `kind: stt` (slug recorded).
- [ ] Multipart `POST /v1/audio/transcriptions` returns a non-empty transcript (HTTP status and text recorded).
- [ ] CLI `transcribe` path also works or its absence is explained.
- [ ] Scoped fmt/tests/clippy recorded with exit codes (registry tests pass; audio-worker feature tests blocked at link).
- [ ] Branch finalized onto master and evidence filed.

## Non-goals

- Generic Whisper/audio-cpp STT (blocked on a whisper ggml/ASR GGUF model).
- Streaming STT (`TASK-audiocpp-streaming-stt.md`).
- Any registry heuristics beyond what the branch already changes.


git issue: a0bc937
