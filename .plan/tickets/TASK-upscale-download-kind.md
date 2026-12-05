<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: upscale-download-kind

<!-- markdownlint-disable MD013 MD034 MD037 MD050 -->

**Status:** Not Started
**Priority:** medium
**Effort:** Medium
**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

**Summary:**

Add DownloadKind::Upscaler plus metrics 5th slot: extend DownloadKind in crates/api-types/src/api/downloads.rs:12-22, map Upscaler to models/upscale_models in target_dir (crates/server/src/downloads/manager.rs:365-376), add 5th KIND_LABELS entry and kind_slot arm in crates/server/src/downloads/metrics.rs:8,18-25 (currently fixed at 4, exhaustive match goes non-exhaustive otherwise). Ground: upscale-models-2026-12-04.md sections 4-5, upscale-claim-check-2026-12-04.md sections 1,3 seam 1. Caveats: TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability.

**Context:**

(fill in before starting: why this change, constraints, alternatives considered.)

**Acceptance Criteria:**

- [ ] Implementation complete
- [ ] Tests passing
- [ ] Documentation updated
