<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: TASK-stt-nextgen-provider-order

<!-- markdownlint-disable MD013 MD034 MD037 MD050 -->

**Status:** Not Started
**Priority:** medium
**Effort:** Medium
**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

**Summary:**

Summary: Next-gen STT provider order: whisper-large-v3-turbo first, qwen3_asr second, parakeet-tdt third. Research: `.tmp/research/stt-nextgen-trade-2026-12-04.md`. No fixtures exist — expectations are literature + code-readiness only.

Grounded readiness: whisper-large-v3-turbo — whisper.cpp via whisper-rs 0.16 (`crates/audio-worker/Cargo.toml:21`), catalogued (`catalog.json:240-256` ggml-large-v3-turbo.bin, MIT), WhisperStt::load (`stt.rs:60-74`), default stt-vulkan feature — zero new machinery, safe default (~800M params, large-v3 quality class, order-of-magnitude less decode). qwen3_asr — audio.cpp 0.9.0 model-qwen3-asr (`Cargo.toml:123`), wired as AudioCppStt default family (`audiocpp.rs:34-41`, `lib.rs:47`); env-gated ignored test only (`audiocpp/tests.rs:65-95` needs AUDIOCPP_ASR_MODEL), never transcribed real audio in CI; best multilingual bet, blocks are local GGUF + feature-on heavy CMake build + shared-fixture numbers vs turbo. parakeet-tdt-0.6b (~600M, transducer, best English latency/GB) — binding supports it (`model-parakeet-tdt` Cargo.toml:116) but honkbox has no audio-cpp-parakeet feature, not in AUDIOCPP_STT_FAMILIES (`lib.rs:53-58`); blocks are new feature + family-table entry + named-error tests (TASK-audiocpp-stt-provider.md:14-44 pattern), weight-license diligence via upstream docs/model_licenses.md, shared-fixture numbers.

Work: (1) turbo = operator weight acquisition + VRAM-tier note only; (2) qwen3_asr = acquire local ASR GGUF, feature-on build, promote ignored test, publish accuracy/latency vs turbo before default recommendation; (3) parakeet = feature + loader + tests, license diligence, same fixture numbers. Needs shared STT fixture/benchmark (WER + RTF on identical audio) — none exists. Open: qwen3_asr word-timestamp shape vs TranscriptSegment contract (audiocpp.rs:106-174 returns whole-input segments), consumer language mix unknown.

Priority: P2
Effort: Medium
Caveats: TOCTOU: weights operator-supplied, verify at load; security: parakeet weight-license diligence before wiring; authorization: n/a; parallelism: WhisperStt mutex shape unchanged, no new concurrency; lock/unlock lifecycle: follow existing loader guards; partial failure: named errors for missing weights/features; rollback: family-table entries additive; stale state: AUDIOCPP_ASR_MODEL env-gated test stays ignored without weights; data races: none new; idempotency: n/a; observability: report WER + RTF per fixture run once fixtures exist.

**Context:**

(fill in before starting: why this change, constraints, alternatives considered.)

**Acceptance Criteria:**

- [ ] Implementation complete
- [ ] Tests passing
- [ ] Documentation updated
