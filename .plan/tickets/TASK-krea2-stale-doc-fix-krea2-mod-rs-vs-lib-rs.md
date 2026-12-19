<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: Krea2 stale-doc fix (krea2 mod.rs vs lib.rs)

<!-- markdownlint-disable MD013 MD034 MD037 MD050 -->

**Status:** done
**Priority:** low
**Effort:** Medium
**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

**Summary:**

Fix one stale doc comment: crates/ash-backend/src/krea2/mod.rs:1-4 claims no mod krea2 declaration exists in lib.rs, but lib.rs:291 declares pub mod krea2 (ash-compute gated). Rewrite the comment to declared-but-unwired (no route/DTO/lease/loader/availability flag). Per ash-qkm-gaps-stage2-2026-12-04.md §0.1 and §2.1. No behavior change. Caveats: TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability.

**Context:**

(fill in before starting: why this change, constraints, alternatives considered.)

**Acceptance Criteria:**

- [ ] Implementation complete
- [ ] Tests passing
- [ ] Documentation updated

Superseded by TASK-ash-krea2-module-doc-correction (duplicate; kept ticket owns the work).
