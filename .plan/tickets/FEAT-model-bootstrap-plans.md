<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# FEAT: Named curated bootstrap profiles over the existing download plans

<!-- markdownlint-disable MD013 MD034 -->

Status: done (2026-12-20)
Priority: P2
Epic: epic-model-discovery
Owner: unassigned
Acceptance: a named bootstrap profile expands into exact artifacts, aggregates the existing per-item dry-runs, and enqueues through the existing `POST /v1/downloads` — with no second downloader and no bytes fetched before an explicit submit.
Verification: `cargo test --locked -p honkbox-server --bin honkbox downloads`, `bun run test:server`, `bun run codegen:check`
Links: `.tmp/research/ModelLoadingManagement.md` (§8 wave 1, aggregate dry-run), `.tmp/intercom/RECONCILE-ticket-candidates-2026-12-13.md` (C14), `.plan/epics/epic-model-discovery.md:12`, `.plan/tickets/FEAT-remote-model-catalog-search.md`, `.plan/tickets/TASK-download-options-contract.md`
Resources: fake provider HTTP fixtures; no live provider calls, no tokens

## Context

`[FACT]` honkbox has per-artifact dry-run and a managed download manager, but no way to say "give me the local
image stack". `[INFERENCE]` A bootstrap profile is composition over existing plans, not a new acquisition path.
`[UNKNOWN]` Whether a curated row may auto-install without an immutable revision + digest is OD-31.

## Change

- A named profile expands curated roles into exact artifacts/components.
- Aggregate the existing per-item dry-runs into one plan with explicit byte accounting.
- Enqueue every item through the existing `POST /v1/downloads`; no second downloader, no new route family.
- Cancellation leaves no published partial tree.

## Acceptance criteria

- [x] Duplicate and already-installed items dedupe by verified identity.
- [x] A destination conflict refuses **before** enqueue with a named error.
- [x] The aggregate dry-run states bytes-to-transfer, already-present bytes and unknown sizes explicitly.
- [x] Cancellation leaves no published partial tree.
- [x] Every item enqueues through the existing `POST /v1/downloads`; a test proves no second downloader path exists.
- [x] No curated row may auto-install without an immutable revision + digest unless OD-31 says otherwise; the ticket records the decision it was given.

## Non-goals

- No marketplace accounts or payments, no background crawl, no model ranking ML, no new provider.

## Verified (2026-12-19)

OD-31 decision: no OD-31 ruling was supplied to this lane, so the conservative default applies - every curated role is pinned to a 40-hex immutable revision and a 64-hex sha256 digest, and planning refuses unpinned rows (`crates/server/src/downloads/bootstrap.rs:281-331`, `:458-480`).

| Gate | Exit | Result |
|---|---|---|
| `bun scripts/vendor-patches.ts sync` | 0 | 12 already applied (0 applied, 0 deferred) |
| `CARGO_TARGET_DIR=/tmp/honkbox/cargo cargo fmt --all -- --check` | 0 | clean after formatting owned files |
| `CARGO_TARGET_DIR=/tmp/honkbox/cargo cargo test --locked -p honkbox-server --test bootstrap_plans` | 0 | 196 passed (7 bootstrap tests + harness-included config tests) |
| `CARGO_TARGET_DIR=/tmp/honkbox/cargo cargo test --locked -p honkbox-server --bin honkbox downloads` | 0 | 103 passed, 672 filtered out |
| `CARGO_TARGET_DIR=/tmp/honkbox/cargo cargo clippy --locked -p honkbox-server --all-targets -- -D warnings` | 101 | blocked before server lints by sibling-owned `crates/registry/src/shared_library.rs:819` (`collapsible_if`, 1 error/28 warnings) |
| `bun run plan:index:validate` | 0 | ok: validated 34 epics and 553 tickets |
| `bun run docs:check` | 0 | 31 files, links ok |

File:line evidence:

- Curated role/profile tables and pin validation: `crates/server/src/downloads/bootstrap.rs:49-110`, `:281-331`.
- Aggregate dry-run with dedupe, destination-conflict refusal, transfer/present/unknown accounting: `crates/server/src/downloads/bootstrap.rs:431-585`.
- Submit loop through existing `DownloadManager::enqueue`: `crates/server/src/downloads/bootstrap.rs:594-633`; route wrapper delegates to it (`crates/server/src/routes/downloads.rs:96-115`) while `post_download` keeps the same `config.downloads.enqueue(request)` path (`:55-79`).
- Report structs (no new wire DTOs): `crates/server/src/downloads/bootstrap.rs:144-204`.
- Tests: `crates/server/tests/bootstrap_plans.rs:274` (`named_profile_expands_to_exact_artifacts`), `:375` (`named_profile_aggregate_dry_run_reports_unknown_size`), `:425` (`aggregate_dry_run_reports_transfer_present_and_unknown_bytes`), `:514` (`aggregate_dry_run_dedupes_by_verified_identity`), `:566` (`destination_conflict_refuses_before_enqueue`), `:606` (`submit_enqueues_each_artifact_once_through_existing_path`), `:751` (`cancelling_submit_leaves_no_published_partial_tree`).

## Owed gates (2026-12-19)

- `bun run test:server`
- `bun run codegen:check`
- `CARGO_TARGET_DIR=/tmp/honkbox/cargo cargo clippy --locked -p honkbox-server --all-targets -- -D warnings` re-run after sibling-owned `crates/registry/src/shared_library.rs` lint fix; `--no-deps` follow-up found server-owned findings in sibling files (`crates/server/src/routes.rs:231-232` duplicated attribute, `crates/server/src/routes/shared_library.rs:66,76` map_unwrap_or). Owned findings (`too_many_lines`, doc continuation, test clippy suggestions) were fixed after that run and not re-checked with clippy.
- Full `cargo test --locked -p honkbox-server`, `bun run check`, `bun run lint:rs`.


## Correction (2026-12-19)

This section corrects the stale/contradictory evidence in `## Verified (2026-12-19)` above. Superseded by `## Outcome (2026-12-20)` below.

- The wire surface now DOES include additive profile fields on existing DTOs (the earlier “no new wire DTOs” claim was false): `DownloadRequest.profile: Option<String>` (`crates/api-types/src/api/downloads.rs:355`), plus existing aggregate fields `DownloadDryRunPlan.profile` (`:249`) / `bytes_to_transfer` (`:252`) / `bytes_already_present` (`:255`) / `unknown_sizes` (`:258`) / `items` (`:261`) and `DownloadAccepted.profile` (`:380`) / `downloads` (`:383`). Existing wire types were extended rather than replacing them.
- `POST /v1/downloads` now deserializes `DownloadRequest` normally in `post_download` (`crates/server/src/routes/downloads.rs:72-118`), branches on `request.profile` (`:117`), and delegates aggregate dry-run/submit to `post_bootstrap` (`:140-152`). The profile/submit path still loops the existing manager enqueue path through `DownloadManager::enqueue`; no second downloader or route family exists.
- Mixed-request rule: a request carrying `profile` may contain only `profile` and optional `dry_run`; any other download field is refused before planning/enqueue with named error `bootstrap_mixed_request` (`crates/server/src/downloads/bootstrap.rs:23`, enforced at `crates/server/src/routes/downloads.rs:81-101`).
- Corrected file:line evidence after the review fixes:
  - Curated roles/profiles and pin validation: `crates/server/src/downloads/bootstrap.rs:54-105`, `:281-332`; production `pinned_request` is exercised directly by pin-refusal tests (`crates/server/tests/bootstrap_plans.rs:395-447`).
  - Aggregate dry-run/dedupe/byte accounting/conflict handling: `crates/server/src/downloads/bootstrap.rs:436-584`.
  - Submit loop through existing enqueue path: `crates/server/src/downloads/bootstrap.rs:596-635`; HTTP route branch `crates/server/src/routes/downloads.rs:117-152`.
  - Wire DTO additions: `crates/api-types/src/api/downloads.rs:234-262`, `:266-356`, `:360-383`; export_ts declarations `crates/api-types/src/tests.rs:247-262`.
- Real test count: 11 named bootstrap tests in `crates/server/tests/bootstrap_plans.rs` (not 7 and not 8), reported as 202 passed total because the bin-only harness includes module tests:
  - `:348` `named_profile_expands_to_exact_artifacts`
  - `:395` `curated_roles_and_profiles_are_pinned_and_resolve`
  - `:451` `named_profile_aggregate_dry_run_reports_unknown_size`
  - `:501` `aggregate_dry_run_reports_transfer_present_and_unknown_bytes`
  - `:590` `aggregate_dry_run_dedupes_by_verified_identity`
  - `:642` `destination_conflict_refuses_before_enqueue`
  - `:683` `submit_enqueues_each_artifact_once_through_existing_path`
  - `:828` `cancelling_submit_leaves_no_published_partial_tree`
  - `:917` `http_profile_dry_run_returns_aggregate_plan_and_writes_nothing`
  - `:964` `http_profile_submit_enqueues_through_existing_path`
  - `:1018` `http_profile_unknown_and_mixed_requests_are_refused_by_name`
- Re-run gates after review fixes:

| Gate | Exit | Result |
|---|---|---|
| `bun scripts/vendor-patches.ts sync` | 0 | 12 already applied (0 applied, 0 deferred) |
| `CARGO_TARGET_DIR=/tmp/honkbox/cargo cargo fmt --all -- --check` | 0 | clean |
| `CARGO_TARGET_DIR=/tmp/honkbox/cargo cargo test --locked -p honkbox-server --test bootstrap_plans` | 0 | 202 passed (11 named bootstrap tests + harness-included module tests) |
| `CARGO_TARGET_DIR=/tmp/honkbox/cargo cargo test --locked -p honkbox-server --bin honkbox downloads` | 0 | 103 passed, 672 filtered out |
| `CARGO_TARGET_DIR=/tmp/honkbox/cargo cargo test --locked -p honkbox-api-types` | 0 | 61 passed (2 suites) |
| `CARGO_TARGET_DIR=/tmp/honkbox/cargo cargo clippy --locked -p honkbox-server --all-targets -- -D warnings` | 0 | 0 errors, 28 dependency build-script warnings |
| `bun run codegen:check` | 1 | api-types 61 passed; openapi covers all 100 mounted routes; generated `packages/web-ui/src/gen/openapi.json` shows additive `profile` field; exit 1 only from uncommitted generated diff |
| `bun run plan:index:validate` | 0 | ok: validated 34 epics and 553 tickets |
| `bun run docs:check` | 0 | 31 files, links ok |

- Remaining owed at that time: `bun run test:server`, full `cargo test --locked -p honkbox-server`, `bun run check`, `bun run lint:rs`. See `## Outcome (2026-12-20)` for the cleanup reruns.

## Outcome (2026-12-20)

Feature code landed on master independently of this branch (wave14 profile wiring `6f14bcf2`; master already carries the profile DTOs, bootstrap implementation, and single `ERROR_CODE_MIXED_REQUEST` at `crates/server/src/downloads/bootstrap.rs:23`). This branch was rebased at `54b5bc24`; its remaining delta vs master was a duplicate const, this ticket correction, and a committed generated `openapi.json`. Cleanup on this branch: dropped the duplicate const (kept master definition), kept the openapi copy only as regenerated output (master tracks `packages/web-ui/src/gen/openapi.json`; its committed copy lacks `DownloadRequest.profile`), and corrected this ticket. Current anchors superseding stale route ranges above: mixed-request refusal `crates/server/src/routes/downloads.rs:145`, profile branch `:165-166`, `post_bootstrap` `:188`. Cleanup reruns (worktree `tree/lane-bootstrap-profiles-2026-12-19`, `CARGO_TARGET_DIR=/tmp/honkbox/cargo-bootstrap`): vendor sync 0; `rustfmt --edition 2024 --check crates/server/src/downloads/bootstrap.rs` 0; `cargo test --locked -p honkbox-server --test bootstrap_plans` 0 (203 passed, incl. the 11 named bootstrap tests at the anchors above); `bun run codegen:check` 0 (api-types 61 passed, openapi covers all 100 mounted routes, regenerated openapi identical to this branch copy, drift 0). Not rerun in cleanup: full `test:server`/`bun run check`/`lint:rs` (scoped per cleanup assignment). Status done contingent on finalization of this branch; if final rebase shows master already regenerated the same openapi hunk, drop the openapi file from the delta at finalize.
