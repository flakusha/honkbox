# TASK: Detect Anima family marker and weight-derived block count

Status: postponed
Priority: P3
Epic: epic-ash-native-families
Owner: unassigned
Acceptance: a header-only fixture containing `model.diffusion_model.net.blocks.{i}.*` tensor names resolves to one Anima family variant and reports the number of distinct observed `i` indices; a fixture without that marker stays `Unknown`; no payload bytes are read and no DiT, VAE, LoRA or generation path is opened. The count is data-driven, never the `num_layers = 28` code default and never the research "40 blocks" claim.
Verification: filing gates `bun run plan:index`, `bun run plan:index:check`, `giwt plan check-links`, `bun run audit:plan-refs`, `bunx markdownlint-cli2 .plan/tickets/TASK-ash-anima-detection-block-count.md`; implementation wave (not run here): `cargo test --locked -p honkbox-ash-backend --features ash-compute checkpoint_family` [INFERENCE: test filter name is a proposal, not yet present in code].
Links: `.tmp/intercom/RESEARCH-NOTE-VENDOR-INTEGRATIONS-2026-12-04.md` section (c); `.tmp/research/ash-anima-2026-12-04.md`; `.tmp/research/ash-anima-lora-header-2026-12-04.md` §1 and §6; `crates/ash-backend/src/checkpoint_family.rs:9-20`; `vendor/diffusion-rs/sys/stable-diffusion.cpp/src/model/diffusion/anima.hpp:32-58,572-587`.
Resources: generated header-only safetensors fixtures in a unique `mktemp -d "$PWD/.tmp/ash-anima-detect.XXXXXX"` directory; no model weights, download, network, GPU, device lease, port, database or build in this cycle.

## Scope

Add one detection seam only: an Anima marker scan and a block count derived from
the observed tensor indices. The current enum holds `Sd15`, `Sd2`, `Sdxl` and
`Unknown` and is explicitly header-only (`checkpoint_family.rs:9-20`). Upstream
sd.cpp detects Anima by scanning `prefix + ".blocks."` and mounts `AnimaNet` at
`prefix + ".net"` (`anima.hpp:32-58,572-587`), which gives the marker used here.

## Evidence and unknowns

- No local Anima weights or LoRA exist; the only cached Anima repository is a
  config-only partial fetch with 0-byte snapshots
  (`.tmp/research/ash-anima-lora-header-2026-12-04.md` §1).
- `[UNKNOWN]` real v1/v2 block count and whether variants differ in topology.
  Research says 40 blocks; the upstream struct default is 28 and is overridden
  by a weight scan. Neither number is an acceptance constant.
- `INFERENCE`: treating `net.blocks.{i}` index cardinality as the count follows
  the upstream scan; it must be confirmed against one real header before any
  kernel work.

## Non-goals

No architecture claim, DiT forward, VAE bind, LoRA runtime, registry row,
catalog/route wiring, license decision, checkpoint download or Vulkan proof.

Deferred; no Ash full-backend build in this cycle. All work stays in a future
wave after a real header and family admission are available.

git issue: bf1afbd
