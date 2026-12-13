<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: Generate the recommended-model guide and expose lineage labels

<!-- markdownlint-disable MD013 MD034 -->

Status: proposed
Priority: P2
Epic: epic-docs-tooling
Owner: unassigned
Acceptance: `docs/guide/recommended-models.md` is generated from `catalog.json` plus curated role metadata, a check fails when they drift, and the legal/lineage fields a reader needs are exposed on `CatalogEntry`.
Verification: `bun run docs:check`, `bun run plan:index:validate`, `bun run audit:plan-refs`, `bunx markdownlint-cli2 docs/guide/recommended-models.md`, `bun run codegen:check`
Links: `.tmp/research/ModelLoadingManagement.md` (§6 docs, §8 wave 1), `.tmp/intercom/RECONCILE-ticket-candidates-2026-12-13.md` (C15), `.plan/tickets/TASK-notice-rev-drift-guard.md` (done — the drift-guard pattern), `.plan/tickets/TASK-model-license-registry.md` (done), `crates/api-types/src/api/catalog.rs:41` (`CatalogEntry` DTO), `crates/registry/src/lib.rs:239-254` (construction), `crates/server/src/catalog.rs:189`
Resources: the existing catalog manifest; no network

## Context

`[FACT]` `docs/guide/` has 17 files and **no** `recommended-models.md`; curated model guidance today lives outside
the catalog, so it can drift. `[FACT]` `TASK-model-license-registry.md` already renders licence into
capabilities/manifests/NOTICE — this ticket must not create a second licence registry. `[UNKNOWN]` Whether
reduced-refusal rows may appear at all is OD-32; whether a curated default may auto-install is OD-31.

## Change

- Generate `docs/guide/recommended-models.md` from `catalog.json` plus curated role metadata, and fail a check
  when the doc and the manifest drift.
- Expose `license_url`, territory, commercial terms, gating, source URL, sha256 and attribution on `CatalogEntry`
  (additive).
- Reduced-refusal rows are `experimental` and opt-in.

## Acceptance criteria

- [ ] The guide is generated from `catalog.json` + curated role metadata, and a drift check fails when they differ.
- [ ] The seven legal/lineage fields reach `CatalogEntry` additively, with `bun run codegen:check` green.
- [ ] Reduced-refusal rows are marked `experimental` and are opt-in.
- [ ] Every downloadable default has an exact source/revision/digest, or an explicitly blocked unattended-install state.
- [ ] `bun run docs:check` and `bun run audit:plan-refs` show no **new** dangling reference (the guide file is created by this ticket).

## Non-goals

- No second licence registry, no licence determination, no model ranking ML, no marketplace accounts.
