# TASK: Ash Nemo vision tower + patch_merge projector (P2.4)

<!-- markdownlint-disable MD013 MD060 -->

Status: proposed
Priority: P2
Epic: epic-ash-native-families
Owner: unassigned
Acceptance: ash vision path for Nemo: 30-layer vision encoder (1540x1540, patch 14, spatial merge 2) + patch_merge projector (2048->3072) + image token ids 10/12/13 handling in chat template, reusing vision_tower.rs and qwen_image21 patterns.
Verification: synthetic vision proof under ash-llm; `cargo test --locked -p honkbox-ash-backend --features ash-llm`.
Links: `.tmp/intercom/PLAN-nemo-ash-llama-2026-12-18.md` Backend A P2.4; crates/ash-backend/src/vision_tower.rs, qwen_image21.
Resources: plan §Backend A Vision.

## Change

- Implement/reuse vision tower + patch_merge projector + image token handling.

## Acceptance criteria

- [ ] Image tokens produced for a synthetic image input.
- [ ] Projector shape verified (2048->3072).

## Non-goals

No real weights, no multimodal server route changes.

git issue: 1bd6cec
