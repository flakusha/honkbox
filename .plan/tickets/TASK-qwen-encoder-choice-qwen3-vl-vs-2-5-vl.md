<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: Qwen encoder choice: Qwen3-VL vs 2.5-VL

<!-- markdownlint-disable MD013 MD034 MD037 MD050 -->

**Status:** Not Started
**Priority:** high
**Effort:** Medium
**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

**Summary:**

Resolve which vision encoder Qwen-Image 2.1 binds: Qwen3-VL vs Qwen2.5-VL. In-repo constraints: only landed vision tower is Qwen3-VL-style CPU stub (dit/vision_tower.rs:1-8, Qwen3VlBf16Only at :60) and only shared prefill producer is Qwen3.5 (qwen35_prefill_stub.rs, consumed by moss_conditioning.rs:313-342). Default guess Qwen3-VL needs a weight-key citation before code. Per ash-qkm-gaps-stage2-2026-12-04.md §1.2. Research-first; blocks conditioning work. Caveats: TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability.

**Context:**

(fill in before starting: why this change, constraints, alternatives considered.)

**Acceptance Criteria:**

- [ ] Implementation complete
- [ ] Tests passing
- [ ] Documentation updated
