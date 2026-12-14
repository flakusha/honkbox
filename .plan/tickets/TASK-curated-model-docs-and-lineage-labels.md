<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: Generate the recommended-model guide and expose lineage labels

<!-- markdownlint-disable MD013 MD034 -->

Status: done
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

- [x] The guide is generated from `catalog.json` + curated role metadata, and a drift check fails when they differ.
- [x] The seven legal/lineage fields reach `CatalogEntry` additively, with `bun run codegen:check` green.
- [x] Reduced-refusal rows are marked `experimental` and are opt-in.
- [x] Every downloadable default has an exact source/revision/digest, or an explicitly blocked unattended-install state.
- [x] `bun run docs:check` and `bun run audit:plan-refs` show no **new** dangling reference (the guide file is created by this ticket).

## Non-goals

- No second licence registry, no licence determination, no model ranking ML, no marketplace accounts.

## Verified (2026-12-14)

Branch `feat/curated-model-docs-lineage-2026-12-14` (worktree
`tree/feat-curated-model-docs-lineage-2026-12-14`, cut from master `46cb0922`).

- `cargo test --locked -p honkbox-api-types` — 55 passed / 0 failed
  (regenerates `packages/web-ui/src/gen/api-types.ts`; `dprint fmt` applied).
- `bun run codegen:check` — EXIT 0 post-commit (commit 5f62e94e): additive
  CatalogEntry schema diff is exactly the 7 new fields in `api-types.ts` +
  `openapi.json`; 96 mounted routes covered; `git diff --exit-code --
  packages/web-ui/src/gen/` passes with the generated files committed.
- `env -u CARGO_TARGET_DIR cargo test --locked -p honkbox-server
  --no-default-features --bin honkbox catalog` — 20 passed / 0 failed,
  including the new `catalog::tests::lineage_fields_project_onto_catalog_entry`.
- `env -u CARGO_TARGET_DIR cargo clippy --locked -p honkbox-server
  --no-default-features --bin honkbox -- -D warnings` — exit 0 (warnings only
  in vendored whisper-rs-sys/llama-cpp-sys-4 bindgen output).
- `env -u CARGO_TARGET_DIR cargo clippy --locked -p honkbox-api-types
  --all-targets -- -D warnings` — exit 0.
- `cargo fmt --all -- --check` — exit 0.
- `bun test --isolate scripts/generate-recommended-models.test.ts` —
  12 pass / 0 fail (missing/stale metadata, OD-32 reduced-refusal rule,
  blocked vs eligible unattended-install rendering, deterministic lineage
  rendering, drift-detectable deterministic render).
- Drift E2E: appended junk to the guide → `bun run docs:models:check` exit 1;
  `bun run docs:models` → check exit 0.
- `bun run docs:models:check` — exit 0; `bun run docs:check` — exit 0
  (26 files, links ok); `bunx markdownlint-cli2
  docs/guide/recommended-models.md` — 0 issues.
- `bun run plan:index:validate` — exit 0 (34 epics / 539 tickets);
  `bun run plan:index` + `plan:index:check` — exit 0; `bun run audit:plan-refs`
  — exit 0 after regenerating the gitignored plan artifacts (the 32 dangling
  refs seen on the fresh worktree were stale generated artifacts, none in
  `docs/`).
- `bun run format`, `bun run lint`, `bun run lint:padding`, `bun run typecheck`,
  `bun run size` — all exit 0 (`size` advisory overruns are pre-existing).

Notes: no catalog.json entry carries a revision/sha256 today, so every row
honestly renders `blocked (no pinned revision/digest; OD-31 open)`; gated rows
render `blocked (gated)`. No reduced-refusal row exists (OD-32 respected; the
validator + tests enforce the rule for future rows). `docs:check` stays focused
on links; `docs:models:check` is a separate script.
