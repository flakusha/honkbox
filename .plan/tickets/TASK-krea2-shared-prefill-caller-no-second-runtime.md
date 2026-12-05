<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: Krea2 shared-prefill caller (no second runtime)

<!-- markdownlint-disable MD013 MD034 MD037 MD050 -->

**Status:** Not Started
**Priority:** high
**Effort:** Medium
**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

**Summary:**

Add a Krea2-shaped caller of the existing Qwen prefill seam (moss_conditioning.rs:313-342 is the pattern; qwen35_prefill_stub.rs:12 is the producer) without creating a second Qwen runtime. Mark the research TAP/layout numbers (12-layer taps, 512-token layout) citation-needed: they have no code counterpart. Per ash-qkm-gaps-stage2-2026-12-04.md §2.3. Caveats: TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability.

**Context:**

(fill in before starting: why this change, constraints, alternatives considered.)

**Acceptance Criteria:**

- [ ] Implementation complete
- [ ] Tests passing
- [ ] Documentation updated
