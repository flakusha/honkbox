<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: TASK-audio-generation-delegate-order

<!-- markdownlint-disable MD013 MD034 MD037 MD050 -->

**Status:** Not Started
**Priority:** high
**Effort:** Medium
**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

**Summary:**

Summary: Delegate-order verdict for native audio generation: ACE-Step first, Stable Audio Open second, MusicGen deferred. Research: `.tmp/research/audio-generation-native-survey-2026-12-04.md`.

Grounded findings: native is not available for any of the three — audio.cpp 0.9.0 feature list (`vendor/audio-cpp-sys-0.9.0/Cargo.toml:45-153`) has no stable-audio/musicgen/ace-step loader (existing music-adjacent: model-minimax-music3:99, model-controlfoley:60, model-audiosr:50, model-demucs:63); stable-diffusion.cpp is image-only; audio-worker today is STT/TTS/VAD + encode helpers (`crates/audio-worker/src/lib.rs:1-62,383-469`) with no generation backend. Only a Comfy template ticket exists (TASK-comfy-music-workflow-templates.md, proposed, unowned; manifest shard landed, weight pinning + live validation unverified).

Per-model: Stable Audio Open 1.0 (DiT, stereo 44.1kHz, <=47s, large-GB safetensors, discrete-GPU job) — Stability Community License, not OSI-open, commercial above threshold needs paid grant; first-class Comfy (official tutorial + ComfyUI-StableAudioSampler nodes) — delegate second. MusicGen stereo-large (~3.3B, heaviest, discrete-GPU-only) — CC-BY-NC 4.0 fails the commercial path outright; community-node Comfy only — defer; revisit only for a named non-commercial consumer with pinned nodes. ACE-Step 1.x (~3.5B, Apache-2.0, TTM + editing, official Comfy v1/v1.5 tutorials) — clears deny.toml posture and commercial use — delegate first; pin v1 vs v1.5 graphs separately. Job shape (fixed-duration stereo clip) fits the typed-slot + declared-output + manifest-last seam (`workflow_run.rs:326-646`). Open: weight bytes/min VRAM at pinning (operator-supplied, no CI downloads), whether audio ext needs template-schema extension (`workflow_run.rs:538` unproven for audio), Stable Audio grant threshold, loop-lore owns consumption decision.

Priority: P1
Effort: Medium
Caveats: TOCTOU: weight/license diligence at template admission per FEAT-comfy-video-audio-templates.md:87-111; security: pin node-pack provenance per custom-node capability gate; authorization: operator supplies weights; parallelism: fixed-clip jobs fit existing seam; lock/unlock lifecycle: n/a; partial failure: template admission fails closed on missing license evidence; rollback: unpin template without code change; stale state: version-pin v1 vs v1.5 graphs separately; data races: none; idempotency: n/a; observability: manifest-last records weight + template pins per job.

**Context:**

(fill in before starting: why this change, constraints, alternatives considered.)

**Acceptance Criteria:**

- [ ] Implementation complete
- [ ] Tests passing
- [ ] Documentation updated
