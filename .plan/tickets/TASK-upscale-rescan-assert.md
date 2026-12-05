<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: upscale-rescan-assert

<!-- markdownlint-disable MD013 MD034 MD037 MD050 -->

**Status:** Not Started
**Priority:** low
**Effort:** Medium
**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

**Summary:**

Assert-only: upscaler download targets land under a scanned root. Rescan hook already fires per committed file via rescan_signal (crates/server/src/downloads/manager.rs:55-59) into routes/catalog.rs:42-49; no new wiring, add a test asserting models/upscale_models targets trigger rescan. Ground: upscale-models-2026-12-04.md sections 4-5, upscale-claim-check-2026-12-04.md sections 1,3 seam 4. Caveats: TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability.

**Context:**

(fill in before starting: why this change, constraints, alternatives considered.)

**Acceptance Criteria:**

- [ ] Implementation complete
- [ ] Tests passing
- [ ] Documentation updated
