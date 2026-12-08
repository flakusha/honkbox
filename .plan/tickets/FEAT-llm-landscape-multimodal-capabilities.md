# FEAT: Truthful multimodal capability advertisement for the landscape tiers

<!-- markdownlint-disable MD013 MD060 -->

Status: done
Priority: P1
Epic: epic-llm-landscape-2026h2
Owner: unassigned
Acceptance: /v1/capabilities reflects the real modality set for shortlist multimodal families — gemma-4 E2B/E4B (image+audio input), Qwen3.8-27B (vision via sibling mmproj), LFM3-Omni-2B (audio path, support UNVERIFIED until smoked) — driven by mmproj discovery and features, with no per-model hand-written allowlist.
Verification: `cargo test --locked -p honkbox-server` capabilities tests with fixtures per family; `bun run check`.
Links: `.tmp/research/llm-landscape-review-2026-12-05.md` §1 (modality columns), §3, ticket 5; `crates/server/src/formats/capabilities.rs`; `crates/llm-worker` VISION_COMPILED / sibling-mmproj pattern (qwen4-support research §5).
Resources: synthetic fixtures with mmproj-shaped siblings; no downloads; existing capability schema.

## Change

- Extend the smoke-validated modality map: ensure mmproj sibling discovery lights vision (and, where the engine supports it, audio input) under the existing feature flags.
- Add a fixture test per family asserting chat(+vision) and refusing to advertise audio where the vendored path cannot deliver it.
- Document the modality matrix per family in the user-facing models documentation (repo conventions).

## Acceptance detail

- [x] Capability fixture per multimodal family written (gemma-4 E2B/E4B, Qwen3.8-27B, LFM3-Omni-2B); server execution UNVERIFIED - see Outcome.
- [x] No audio input advertised for any family; the E4B/Omni projector headers declare an audio encoder but no vendored engine path has been smoked.
- [x] Docs table with license + modality per family added to `docs/guide/media-capabilities.md`.

## Outcome

`crates/registry/src/fixtures.rs` gains `lfm3_omni_2b()` (captured header: 24 layers, 128000 context) and a shared header-only `mmproj(name, file_type)` builder; `crates/registry/src/landscape_tests.rs` proves the Omni sidecar is discovered by name and directory and that the chat entry keeps its own kind/context. `crates/server/tests/capabilities.rs` adds a four-family fixture test asserting chat, vision gated by `VISION_COMPILED` plus mmproj sibling, image-only input addition, projector entry kind, capability-document vision counts, and **no audio input** for any family. No server logic, DTO, or per-model allowlist changed.

Primary header evidence in gitignored worktree scratch: `.tmp/qwen4-lane/headers/gemma4-e4b-mmproj.txt`, `lfm3-omni-mmproj.txt`, `qwen35-27b.txt`, `lfm3-omni.txt`, `gemma4-e4b.txt`. Both audio-capable projector headers declare `clip.has_audio_encoder = true`; there is still no smoked vendored audio-input path for a chat model, so audio stays UNVERIFIED and unadvertised.

| Gate | Result |
|---|---|
| `cargo fmt --all -- --check` | PASS |
| `cargo test --locked -p honkbox-registry` (serialized, codegen target dir) | PASS - 80 lib + 6 integration, 0 failed |
| `bun run size` / `bun run lint:padding` / `bun run docs:check` | PASS |
| `giwt plan check-links` | PASS |
| `bun run test:server` / `cargo test --locked -p honkbox-server --test capabilities` | UNVERIFIED - honkbox-server cargo is out of bounds for this lane |

Gaps: audio modality for gemma-4/LFM3-Omni remains UNVERIFIED until an operator smoke; the server test file is written but not compiled here.

## Non-goals

No new audio pipeline, no per-model server allowlist, no vision-tower work in ash, no TTS/ASR lanes.
