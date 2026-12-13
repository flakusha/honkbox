<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: Sweep stale `.part` partials instead of only counting them

<!-- markdownlint-disable MD013 MD034 -->

Status: in-progress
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
- [ ] `bun run test:server` is green and no existing resume fixture regresses.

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
