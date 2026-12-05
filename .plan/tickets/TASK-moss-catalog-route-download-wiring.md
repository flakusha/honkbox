<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: MOSS catalog-route-download wiring

<!-- markdownlint-disable MD013 MD034 MD037 MD050 -->

**Status:** Not Started
**Priority:** medium
**Effort:** Medium
**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

**Summary:**

Wire MOSS the way Qwen-Image 2.1 is wired: catalog.json has only the qwen-image-21 row (:342-358) with no krea2/moss rows, and the server has qwen_image21_admission.rs but no MOSS admission module and no per-family route. Add catalog row plus admission module reusing license_gate::check (qwen_image21_admission.rs:8) plus route/download wiring. Per ash-qkm-gaps-stage2-2026-12-04.md §3. Caveats: TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability.

**Context:**

(fill in before starting: why this change, constraints, alternatives considered.)

**Acceptance Criteria:**

- [ ] Implementation complete
- [ ] Tests passing
- [ ] Documentation updated
