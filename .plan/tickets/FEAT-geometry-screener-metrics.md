<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# FEAT: Geometry screener metrics as a pure module

<!-- markdownlint-disable MD013 MD034 -->

Status: proposed
Priority: P1
Epic: epic-binary-formats
Owner: unassigned
Acceptance: a pure, unit-tested module reports named geometry metrics (bounding box, NaN/Inf, index range, edge incidence) and turns each violation into a named rejection — with no threshold asserted before a corpus exists.
Verification: `cargo test --locked -p honkbox-server --bin honkbox screener`, `bun run test:server`
Links: `.tmp/research/procedural-modeling-processing-sidecar-to-rust-2026-12-13.md` (§7 matrix, §8 step 1), `.tmp/intercom/RESEARCH-procedural-modeling-followups-2026-12-13.md` (row 2), `.tmp/intercom/RECONCILE-ticket-candidates-2026-12-13.md` (C21), `.tmp/intercom/INVENTORY-plan-3d-downloads-2026-12-13.md` (§6 row 9: no screener in honkbox; nearest is loop-lore's `TASK-mesh-qa-and-repair-chain`)
Resources: tiny in-memory meshes; no external tools, no corpus

## Context

`[FACT]` No geometry screener exists in honkbox; the nearest neighbour is a loop-lore ticket in another repo.
`[INFERENCE]` Metric **definitions** are contract work that can land now; metric **thresholds** need a local
corpus that does not exist (`TASK-fixture-license-allowlist` and the deferred corpus ticket are the blockers).

## Change

- A one-page note maps every metric to a stable name before code lands.
- A pure module computes bounding box, NaN/Inf presence, index range and edge incidence.
- Each violation is a named rejection, never a panic.
- The module is wired into the `FEAT-model-format-gate-wiring` seam.

## Acceptance criteria

- [ ] A one-page note maps every metric to a name, and the module's names match it exactly.
- [ ] The module is pure and unit-tested for bounding box, NaN/Inf, index range and edge incidence.
- [ ] Each violation produces a named rejection; no input panics.
- [ ] The metric-definition note (listed under `## Resources`) names every metric the module exposes, and the module exposes no metric that the note does not name.

## Non-goals

- No winding repair, weld, degenerate/duplicate removal or booleans (G0–G5 algorithm work, blocked on a corpus), no
  decimation (`lod.rs:3`), no pass/fail verdict.
- The metric harness asserts no threshold: any bound must come from a corpus, and the ticket names the measurement instead of a number.
