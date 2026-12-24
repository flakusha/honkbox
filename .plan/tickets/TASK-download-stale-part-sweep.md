<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: Sweep stale `.part` partials instead of only counting them

<!-- markdownlint-disable MD013 MD034 -->

Status: done
Priority: P2
Epic: epic-managed-model-acquisition
Owner: unassigned
Acceptance: partials with no live job are swept after a configured age, resumable partials of running jobs always survive, and the sweep reports what it removed.
Verification: `cargo test --locked -p honkbox-server --bin honkbox downloads`, `bun run test:server`
Links: `.tmp/research/model-downloads-and-management-deep-dive-2026-12-13.md` (G-4, §12 draft 5), `.tmp/intercom/RECONCILE-ticket-candidates-2026-12-13.md` (C05), `.tmp/intercom/INVENTORY-plan-3d-downloads-2026-12-13.md` (§6 row 4: no ticket; `sidecars.rs:57-58`), `crates/server/src/downloads/sidecars.rs:57-66`
Resources: per-test temp download roots with fabricated `.part` / `.part.meta.json` pairs

## Context

`[FACT]` `sidecars.rs:57-58` says partials are "deliberately kept for resume, never swept" and the startup path
only logs a count. `[INFERENCE]` A disk-full event therefore leaves the disk full: the partials that caused it are
never reclaimed. No ticket exists (inventory §6 row 4).

## Change

- Give `count_stale_parts` a sweep path: remove `.part` + `.part.meta.json` pairs older than a configured age
  that belong to no live job, and report the count removed.
- A partial belonging to a running job is never swept, regardless of age.
- The age threshold is explicit in code/config; there is no implicit default that deletes bytes silently.

## Acceptance criteria

- [x] A fixture with an aged orphan `.part` shows it removed and the removed count reported.
- [x] A `.part` belonging to a running job survives the sweep (fixture).
- [x] With no configured age threshold, the sweep returns an empty removal list and removes no file (fixture in `crates/server/src/downloads/sidecars.rs`).
- [x] The startup log distinguishes "counted" from "swept".
- [x] `bun run test:server` is green and no existing resume fixture regresses. Verified 2026-12-24 on residuals tip `5349719f1`: `CARGO_TARGET_DIR=/tmp/honkbox/cargo-residuals bun run test:server` EXIT 0 (126 binaries, 66,471 passed, 0 failed, 91 ignored; log `.tmp/intercom/test-server-residuals-final2-2026-12-24.log`).

## Non-goals

- No quota, eviction or pinning policy (OD-01), no deletion of committed model bytes, no cross-process locking.

## Outcome

Implemented 2026-12-13 (`crates/server/src/downloads/sidecars.rs`, `state.rs`, `main.rs`):

- `sweep_stale_parts(root, max_age, live, now) -> SweepReport` removes aged orphan `.part` +
  `.part.meta.json` pairs, keeps partials whose destination a live job claims, keeps young
  partials (or ones whose age cannot be read), and reports `removed` / `kept_live` /
  `kept_young`.
- `STALE_PART_MAX_AGE` (one week, explicit constant) is the startup policy; `max_age = None`
  removes nothing (no implicit default ever deletes bytes).
- Startup logs `counted` and `swept` separately, plus the kept counts.
- `DownloadManager::live_destinations()` exposes the destination claims the sweep consults.

Gates: `cargo test ... --bin honkbox downloads` 49 passed; `--test downloads` 503 passed /
1 ignored; `cargo clippy -p honkbox-server --no-default-features --all-targets -D warnings`
exit 0; `cargo fmt --all -- --check` exit 0. One broad gate remains unchecked: full
`bun run test:server` (default features) was not run in this focused lane.

## Verified (2026-12-19)

Scoped gates green on master `12486d7e` (dev checkout, `CARGO_TARGET_DIR=/tmp/honkbox/cargo`):

| Gate | Exit | Result |
|---|---|---|
| `bun scripts/vendor-patches.ts sync` | 0 | 12 patches already applied |
| `CARGO_TARGET_DIR=/tmp/honkbox/cargo cargo fmt --all -- --check` | 0 | clean |
| `CARGO_TARGET_DIR=/tmp/honkbox/cargo cargo test --locked -p honkbox-server --test downloads` | 0 | 732 passed, 0 failed, 1 ignored (733) |
| `CARGO_TARGET_DIR=/tmp/honkbox/cargo cargo test --locked -p honkbox-server --test download_options` | 0 | 110 passed, 0 failed |
| `CARGO_TARGET_DIR=/tmp/honkbox/cargo cargo test --locked -p honkbox-server --test download_contract_http` | 0 | 704 passed, 0 failed, 1 ignored (705) |
| `CARGO_TARGET_DIR=/tmp/honkbox/cargo cargo test --locked -p honkbox-server --bin honkbox downloads` | 0 | 103 passed, 0 failed, 669 filtered; includes `downloads::sidecars::tests::{sweep_walks_a_bounded_depth_and_reports_final_targets,no_root_removes_nothing,a_partial_newer_than_now_is_kept,the_sweep_age_threshold_is_inclusive}` |
| `bun run plan:index:validate` | 0 | validated 34 epics and 553 tickets |
| `bun run docs:check` | 0 | 31 files, links ok |

Code evidence: `crates/server/src/downloads/sidecars.rs:81` (`STALE_PART_MAX_AGE`), `:100-138` (`sweep_stale_parts`), sweep tests at `sidecars.rs:477,502,521,524,533,553` and orphan/live-job fixtures at `crates/server/src/downloads/tests.rs:304,324,344,358`; startup call/log at `crates/server/src/main.rs:1229-1242`; `DownloadManager::live_destinations` at `crates/server/src/downloads/state.rs:590`.

Status set to `done` 2026-12-24: the `:36` box above is ticked on the full-suite EXIT 0 recorded under `## Suite blocker resolved (2026-12-24)`; the scoped suites above remain the sweep-specific evidence.

## Owed gates (2026-12-19)

- Resolved 2026-12-24: `bun run test:server` EXIT 0 (see below); no gate remains owed from this ticket. `bun run codegen:check` / `bun run check` were not claimed in this closeout.

## Suite blocker resolved (2026-12-24)

- The 2026-12-19 EXIT 101 at `--test discovery_inference` is resolved: those
  checksum-admission expectations were stale (discovery_inference stale-resolved). The
  remaining residuals behind the later red runs were R1/R3 expectation drift, R2 a real
  replay-annotation bug, and R4/R8/R9 test defects (R9: shared metrics-grid
  serialization, commit `5349719f1`).
- Full suite green 2026-12-24 on residuals tip `5349719f1`:
  `CARGO_TARGET_DIR=/tmp/honkbox/cargo-residuals bun run test:server` EXIT 0
  (126 binaries, 66,471 passed, 0 failed, 91 ignored;
  `.tmp/intercom/test-server-residuals-final2-2026-12-24.log`).

## Verified (2026-12-23)

Scoped gates green in `tree/ironout-2026-12-23` (branch `ironout-2026-12-23`, base master `42d509da`), `CARGO_TARGET_DIR=/tmp/honkbox/cargo-ironout`:

| Gate | Exit | Result |
|---|---|---|
| `cargo test --locked -p honkbox-server --bin honkbox downloads` | 0 | 108 passed, 0 failed, 767 filtered |
| `cargo test --locked -p honkbox-server --bin honkbox downloads::sidecars` | 0 | 9 passed, 0 failed, 866 filtered (includes the sweep fixtures) |

The broad acceptance box at `:36` (`bun run test:server` green) was UNTICKED in this 2026-12-23 closeout and is now ticked: superseded 2026-12-24 by the full-suite EXIT 0 in `## Suite blocker resolved (2026-12-24)`. No resume fixture regressed in the scoped suites.
