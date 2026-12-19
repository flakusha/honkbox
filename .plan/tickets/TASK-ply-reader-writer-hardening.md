<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: Wrap `ply-rs` behind the `model_formats` vocabulary with bounds

<!-- markdownlint-disable MD013 MD034 -->

Status: proposed
Priority: P2
Epic: epic-binary-formats
Owner: unassigned
Acceptance: PLY reading and writing go through the `model_formats` vocabulary with element-count and list-property bounds, `binary_big_endian` is rejected by name, and the writer's bytes are golden-diffed.
Verification: `cargo test --locked -p honkbox-server --bin honkbox model_formats`, `bun run test:server`
Links: `.tmp/research/procedural-modeling-io-sidecar-to-rust-2026-12-13.md` (PLY section, step 3), `.tmp/intercom/RECONCILE-ticket-candidates-2026-12-13.md` (C32), `.tmp/intercom/INVENTORY-plan-3d-downloads-2026-12-13.md` (§2 area-A gap: no native mesh decoder), `.plan/tickets/TASK-model-format-validation.md` (done — header gates only)
Resources: small PLY fixtures (ASCII, binary little-endian, binary big-endian, oversized list property); no external tools

## Context

`[FACT]` `TASK-model-format-validation.md` landed PLY **header** gates; there is no native PLY reader in honkbox.
`[INFERENCE]` `ply-rs` is the smallest credible dependency; whether it is already in the lockfile must be
confirmed with `cargo tree` before this ticket is started.

## Change

- Wrap `ply-rs` behind the `model_formats` vocabulary so PLY errors become named rejections.
- Bound element counts and list-property payload sizes; an oversized file is rejected before allocation.
- Reject `binary_big_endian` **naming the encoding** rather than failing generically.
- Golden-diff the writer's output bytes.

## Acceptance criteria

- [ ] PLY read and write go through the `model_formats` vocabulary and produce named rejections.
- [ ] An oversized element count or list property is rejected before allocation, with a named code.
- [ ] `binary_big_endian` is rejected with the encoding named in the error.
- [ ] The writer's bytes are golden-diffed against a committed fixture.
- [ ] No new dependency beyond `ply-rs` (confirmed by `cargo tree`).

## Non-goals

- No PLY→GLB conversion pipeline, no point-cloud/LAS work, no geometry repair.

- Claimed 2026-12-19 by lane `wave14-2026-12-19`; Status stays `proposed` until code lands (`LANE-wave14-2026-12-19.md`).
