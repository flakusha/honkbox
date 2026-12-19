<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: Kokoro library TTS real dogfood (multi-file download + synthesis)

<!-- markdownlint-disable MD013 MD034 -->

Status: in progress (real synthesis dogfooded 2026-12-16; staged-download defect open)
Priority: P2
Epic: epic-audio-streaming
Owner: unassigned
Acceptance: a real multi-file Kokoro model set (any-tts 0.2 layout) is downloaded through honkbox's own download path into `<data_dir>/models/tts`, discovered by the registry as `kind: tts`, and `POST /v1/audio/speech` synthesizes a non-empty RIFF/WAVE response with `--tts-backend kokoro` (and the CLI `synthesize` path), recorded with file sizes and sha256 digests.
Verification: `cargo build --locked -p honkbox-server`; server `serve --tts-backend kokoro --tts-model <slug>` plus `curl -X POST /v1/audio/speech`; CLI `synthesize --tts-backend kokoro --model <slug> --text ... --voice af_heart --out <wav>`; `file <wav>` is non-empty RIFF/WAVE; `bun run test:server`.
Links: `.tmp/intercom/PLAN-kokoro-dogfood-2026-12-16.md` (§2 library path, §2.8 caveats), `.tmp/intercom/PLAN-dogfood-next-items-2026-12-16.md` (P1), `.tmp/intercom/FIXED-kokoro-card-dryrun-2026-12-16.md`, `.tmp/intercom/FIXED-kokoro-anytts-layout-dryrun-2026-12-16.md`, `.tmp/intercom/FIXED-kokoro-hexgrad-full-dryrun-2026-12-16.md`, `.tmp/intercom/FIXED-kokoro-real-download-2026-12-16.md`, `crates/audio-worker/src/tts.rs`, `crates/server/src/backends.rs`, `crates/server/src/routes/audio_speech.rs`, `crates/server/src/catalog.json`, `TASK-audio-voices-loaded-backend-truth.md`, `TASK-audiocpp-tts-provider.md`, `TASK-ash-audio-tts-one-family.md`, `crates/server/src/downloads/staged_tree.rs`
Sources: `.tmp/intercom/RECONCILE-intercom-research-2026-12-16.md` (row 3, rank 1)
Resources: CPU only (any-tts/candle, `DeviceSelection::Cpu` hardcoded); Kokoro-82M class model (~330 MB); no GPU, no network in CI.

## Context

- The library path is real code: `KokoroTts` in `crates/audio-worker/src/tts.rs` loads via `any-tts 0.2` (`ModelType::Kokoro`, CPU) and the server has `--tts-backend kokoro`, the `synthesize` CLI and `POST /v1/audio/speech`.
- `any-tts` 0.2 disk layout, confirmed from runtime logs: it auto-discovers `<dir>/config.json`, one `<dir>/*.pth` weights file, and `<dir>/voices/*.pt` voice embeddings. `crates/registry` did not treat `.pth` as a TTS weight extension, so the downloaded `kokoro-v1_0.pth` was invisible as a `kind: tts` entry; the dogfood branch adds `pth` to `TTS_EXTENSIONS` (covered by `anytts_kokoro_layout_scans_as_tts` in `crates/registry/src/tests.rs`).
- Download dogfood (2026-12-16, rebuilt `honkbox-server` from the branch): plain single-file HF downloads into `models/tts` work and verify the published LFS digest (`config.json` 2351 B; `kokoro-v1_0.pth` 327212226 B; `voices/af_heart.pt` 523425 B sha256 `0ab5709b8ffab19bfd849cd11d98f75b60af7733253ad0d67b12382a102cb4ff`). Any request that takes the staged plan boundary (`destination_root`, `path`, or an `allow_patterns` tree, `crates/server/src/downloads/staged_tree.rs`) initially failed with `unexpected HTTP status 404 Not Found` for the SAME source URL that succeeds unstaged; after rebasing onto master `8959b5bf fix(downloads): fetch single-file plans from the request URL`, staged `destination_root` and `path` downloads both succeed (af_alloy.pt 523425 B, digest verified) (af_heart.pt: plain target done+verified, staged target `tts/voices/af_heart.pt` 404 on two attempts; `samples/af_heart_0.wav`: plain done, staged 404). Failure class was `network_transient`; the staged fetch was fixed on master before this branch rebased. The earlier "401 from the HF resolve URL" report was a direct-provider attempt and did not reproduce as a token defect (the same token resolves the same URL fine outside honkbox).
- Because of the staged defect, the voice file's bytes were acquired through honkbox's plain download (digest-verified) and placed under `voices/` by hand to match the any-tts layout; no curl side-load is needed for the final set.
- The ash Kokoro path is a separate stub (`TASK-ash-audio-tts-one-family.md`); this ticket is the library path only.
- Operator decision recorded 2026-12-16: a real multi-file Kokoro download into `models/tts` is approved.

## Scope

- Review the model card/license and record the decision; pin a 40-hex revision and, where published, a sha256 digest.
- Diagnose the staged-plan 404 in `staged_tree.rs` (the same URL succeeds through the plain flow) and fix it, or keep this ticket bound to a filed defect until it is fixed.
- Confirm `GET /v1/models` lists the set as `kind: tts` and run one real synthesis through both the CLI and the HTTP route.
- Record evidence in `.tmp/intercom/FIXED-dogfood-kokoro-<date>.md`: binary/features, command, slug/path/sha256, HTTP status, output WAV size/sha256.

## Acceptance criteria

- [x] Real download via honkbox into `models/tts`, with the pinned revision and per-file digest record (weights/config through the plain HF flow; voice placed under `voices/` by hand because staged targets 404).
- [x] Registry discovery shows the Kokoro set as `kind: tts` (237 models discovered after the `.pth` extension fix; `tts:kokoro-v1_0.pth`).
- [x] `/v1/audio/speech` with `--tts-backend kokoro` returns a non-empty RIFF/WAVE (HTTP 200; 157244 B first run, 99644 B after the layout change; ffprobe: wav, pcm_s16le, 24000 Hz, mono).
- [x] CLI `synthesize` produces the same non-empty WAV (`{"backend_id":"kokoro-cpu","sample_rate":24000,"samples":49200}`, 2.05 s).
- [x] The staged-download 404 is explained and fixed (`8959b5bf`); verified post-rebase.
- [ ] Evidence file records sizes, sha256, and exact commands without secrets.

## Non-goals

- The ash Kokoro implementation (`TASK-ash-audio-tts-one-family.md`).
- Full model-metadata analysis; voice cloning; GPU/hybrid Kokoro; loudness processing.


git issue: 5245ebe
