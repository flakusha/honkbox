<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: Kokoro library TTS real dogfood (multi-file download + synthesis)

<!-- markdownlint-disable MD013 MD034 -->

Status: proposed
Priority: P2
Epic: epic-audio-streaming
Owner: unassigned
Acceptance: a real multi-file Kokoro model set (any-tts 0.2 layout) is downloaded through honkbox's own download path into `<data_dir>/models/tts`, discovered by the registry as `kind: tts`, and `POST /v1/audio/speech` synthesizes a non-empty RIFF/WAVE response with `--tts-backend kokoro` (and the CLI `synthesize` path), recorded with file sizes and sha256 digests.
Verification: `cargo build --locked -p honkbox-server`; server `serve --tts-backend kokoro --tts-model <slug>` plus `curl -X POST /v1/audio/speech`; CLI `synthesize --tts-backend kokoro --model <slug> --text ... --voice af_heart --out <wav>`; `file <wav>` is non-empty RIFF/WAVE; `bun run test:server`.
Links: `.tmp/intercom/PLAN-kokoro-dogfood-2026-12-16.md` (§2 library path, §2.8 caveats), `.tmp/intercom/PLAN-dogfood-next-items-2026-12-16.md` (P1), `.tmp/intercom/FIXED-kokoro-card-dryrun-2026-12-16.md`, `.tmp/intercom/FIXED-kokoro-anytts-layout-dryrun-2026-12-16.md`, `.tmp/intercom/FIXED-kokoro-hexgrad-full-dryrun-2026-12-16.md`, `.tmp/intercom/FIXED-kokoro-real-download-2026-12-16.md`, `crates/audio-worker/src/tts.rs`, `crates/server/src/backends.rs`, `crates/server/src/routes/audio_speech.rs`, `crates/server/src/catalog.json`, `TASK-audio-voices-loaded-backend-truth.md`, `TASK-audiocpp-tts-provider.md`, `TASK-ash-audio-tts-one-family.md`
Sources: `.tmp/intercom/RECONCILE-intercom-research-2026-12-16.md` (row 3, rank 1)
Resources: CPU only (any-tts/candle, `DeviceSelection::Cpu` hardcoded); Kokoro-82M class model (~330 MB); no GPU, no network in CI.

## Context

- The library path is real code: `KokoroTts` in `crates/audio-worker/src/tts.rs` loads via `any-tts 0.2` (`ModelType::Kokoro`, CPU) and the server has `--tts-backend kokoro`, the `synthesize` CLI and `POST /v1/audio/speech`.
- Only dry-runs have happened so far. The real `POST /v1/downloads` attempt (56 files, pinned revision `f3ff3571791e39611d31c381e3a41a3af07b4987` of `hexgrad/Kokoro-82M`) failed for every file with `unexpected HTTP status 401 Unauthorized` from the HF resolve URL; the bytes were fetched directly from Hugging Face outside honkbox. A `FIXED-*` filename overstates an open provider-path defect.
- `any-tts` 0.2's expected on-disk Kokoro layout is unconfirmed: the catalog row names `hexgrad/kokoro` / `onnx/kokoro-v1.0.onnx` while the runtime is candle Kokoro fed a model directory.
- The ash Kokoro path is a separate stub (`TASK-ash-audio-tts-one-family.md`); this ticket is the library path only.
- Operator decision recorded 2026-12-16: a real multi-file Kokoro download into `models/tts` is approved.

## Scope

- Review the model card/license and record the decision; pin a 40-hex revision and, where published, a sha256 digest.
- Confirm the `any-tts` 0.2 Kokoro required file set from the crate source/docs; if it is a directory set, use a tree/`allow_patterns` download into `<data_dir>/models/tts` through the honkbox download manager (not a side-load from curl).
- Diagnose and record the HF-provider 401 (is it the missing token env, a resolve-redirect issue, or a provider bug?); link or file the provider defect instead of working around it silently.
- Confirm `GET /v1/models` lists the set as `kind: tts` and run one real synthesis through both the CLI and the HTTP route.
- Record evidence in `.tmp/intercom/FIXED-dogfood-kokoro-<date>.md`: binary/features, command, slug/path/sha256, HTTP status, output WAV size/sha256.

## Acceptance criteria

- [ ] Real download via honkbox (no direct HF side-load) into `models/tts`, with the pinned revision and per-file digest record.
- [ ] Registry discovery shows the Kokoro set as `kind: tts`.
- [ ] `/v1/audio/speech` with `--tts-backend kokoro` returns a non-empty RIFF/WAVE (headers include `X-Job-Id`; `X-Bundle-Id` when written).
- [ ] CLI `synthesize` produces the same non-empty WAV.
- [ ] The HF-provider 401 is explained and either fixed or bound to an explicit defect ticket.
- [ ] Evidence file records sizes, sha256, and exact commands without secrets.

## Non-goals

- The ash Kokoro implementation (`TASK-ash-audio-tts-one-family.md`).
- Full model-metadata analysis; voice cloning; GPU/hybrid Kokoro; loudness processing.


git issue: 5245ebe
