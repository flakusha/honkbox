<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: validator-properties-2test-residual

<!-- markdownlint-disable MD013 MD034 -->

**Status:** done
**Priority:** low
**Effort:** Medium
**Epic:** epic-capabilities-contract
**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

**Summary:**

The two failing tests in `crates/server/tests/validator_properties.rs` — `images_validation_contract` and `downloads_repo_rejects_every_implausible_shape` — were the residual from the 2026-12-15 closeout (`.tmp/intercom/FIXED-b6-closeout-2026-12-15.md:39`). Both are fixed in the current tree; nothing remains.

**Context:**

`[FACT]` The downloads pair failed with "expected 400 BadRepo, got 500 NoModelsRoot": `DOWNLOADS_APP` built on `base_config`, whose `DownloadManager::new(None)` makes repo validation unreachable (analysis in `.tmp/intercom/FIXED-validator-residual-2026-12-11.md:33-50`, fix decision at `:52-80`). `[FACT]` `images_validation_contract` expected 200 but the stub pipeline now refuses conditioning with 501 `conditioning_unsupported` (`.tmp/intercom/FIXED-b6-closeout-2026-12-15.md:37-39`). Both were fixed fixture-side per `.tmp/intercom/FIXED-server-tests-fix-2026-12-15.md:20-21`: a `ConditioningTolerantSd` test double for the accept-and-record path, and a seeded downloads root plus an assertion matching the actual (non-Debug-quoted) repo contract.

**Acceptance Criteria:**

- [x] `DOWNLOADS_APP` seeds a real `models_root` so the `BadRepo` rejection path is reachable (`crates/server/tests/validator_properties.rs:412-421`).
- [x] `images_validation_contract` runs against a conditioning-tolerant double instead of the refusing stub (`crates/server/tests/validator_properties.rs:257-306`), test at `:876`.
- [x] `downloads_repo_rejects_every_implausible_shape` no longer asserts a `{repo:?}` Debug-quote the body never contains (`crates/server/tests/validator_properties.rs:1156`).

## Outcome (2026-12-24)

Already done on master; no gates run (docs-only edit). Read-verified in worktree `tree/wave47-2026-12-24`:

- Fixture `DOWNLOADS_APP` now seeds `DownloadManager::new(Some(tmp_root()))` (`crates/server/tests/validator_properties.rs:412-421`), exactly the fix prescribed in `.tmp/intercom/FIXED-validator-residual-2026-12-11.md:62-80`.
- `ConditioningTolerantSd` (`crates/server/tests/validator_properties.rs:257`) is wired into the app state (`:306`) and backs `images_validation_contract` (`:876`); `downloads_repo_rejects_every_implausible_shape` at `:1156`.

Evidence trail: `.tmp/intercom/FIXED-b6-closeout-2026-12-15.md:35-39` (the 2 failing tests), `.tmp/intercom/FIXED-validator-residual-2026-12-11.md` (root-cause analysis + prescribed fixture fix), `.tmp/intercom/FIXED-server-tests-fix-2026-12-15.md:20-21` (both fixes applied). Scoped re-verification command if ever needed: `cargo test --locked -p honkbox-server --test validator_properties images_validation_contract downloads_repo`.
