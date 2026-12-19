<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# FEAT: Named curated bootstrap profiles over the existing download plans

<!-- markdownlint-disable MD013 MD034 -->

Status: in-progress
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
