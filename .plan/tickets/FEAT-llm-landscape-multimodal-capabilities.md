# FEAT: Truthful multimodal capability advertisement for the landscape tiers

<!-- markdownlint-disable MD013 MD060 -->

Status: proposed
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

- [ ] Capability fixture per multimodal family green.
- [ ] No advertisement beyond verified modality (audio marked UNVERIFIED until the smoke lands).
- [ ] Docs table updated with license + modality per family (research §1 licensing note).

## Non-goals

No new audio pipeline, no per-model server allowlist, no vision-tower work in ash, no TTS/ASR lanes.
