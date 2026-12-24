<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: upscale-license-manifest-gate-wiring

<!-- markdownlint-disable MD013 MD034 -->

**Status:** done
**Priority:** medium
**Effort:** Medium
**Epic:** epic-sd-native-backend
**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

**Summary:**

Wire the license gate for upscaler weights: the resolved upscaler slug must ride `license_gate::gate` in the image-generation route, and the ESRGAN manifest rows must resolve to BSD-3-Clause license records. Fully covered by `TASK-upscale-license-manifest.md` (Status: done), which records the wiring, the alias fail-open fix, and the verified gates; this ticket tracked the same slice and is closed by that outcome.

**Context:**

`[FACT]` `TASK-upscale-license-manifest.md` Outcome 2026-12-11: the upscaler gate was wired and tested — resolved slug gated via `license_gate::gate` in `routes/images_generate.rs`, catalog test `upscaler_license_rows_key_on_landed_manifest`, licenses suite 183 passed / 0 failed (`.tmp/intercom/FIXED-upscale-license-verify-2026-12-11.md`). `[FACT]` A later lane fixed the raw-slug alias fail-open: `resolve_upscaler` now returns the resolved catalog slug, and `record_for_slug` matches every declared name (`TASK-upscale-license-manifest.md` Outcome 2026-12-11 "verified + fixed").

**Acceptance Criteria:**

- [x] The image-generation route gates the resolved upscaler slug through `license_gate::gate` (`crates/server/src/routes/images_generate.rs:986-997`).
- [x] `record_for_slug` matches aliases via `matches_name` (`crates/server/src/licenses.rs:112-114`).
- [x] The ESRGAN manifest rows exist for the license lookup (`crates/server/src/catalog.json:379,396`).
- [x] Gate-verified under `TASK-upscale-license-manifest.md` (licenses suite 183→185 passed / 0 failed).

## Outcome (2026-12-24)

Already done on master; no gates run (docs-only edit). Read-verified in worktree `tree/wave47-2026-12-24`:

- Upscaler resolution and gating: `resolve_upscaler` called at `crates/server/src/routes/images_generate.rs:986`, `license_gate::gate` at `:997` (second call site `:1055`).
- Alias-safe record lookup: `crates/server/src/licenses.rs:112-114` matches via `ModelCatalogEntry::matches_name`.
- Manifest rows: `crates/server/src/catalog.json:379` (`RealESRGAN_x4plus.pth`) and `:396` (`RealESRGAN_x4plus_anime_6B.pth`).

Evidence trail: `.plan/tickets/TASK-upscale-license-manifest.md` (Outcomes 2026-12-10/11, Status: done), `.tmp/intercom/FIXED-upscale-license-verify-2026-12-11.md`. This ticket is a narrow duplicate of that one; closed as done with the wiring landed.
