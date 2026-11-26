<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: llama.cpp slot save/load hooks in llm-worker

**Status:** Not Started
**Priority:** medium
**Effort:** Medium
**Epic:** epic-persistent-inference-cache
**Tags:** llm, cache
**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

**Summary:**

Expose slot save/load hooks in llm-worker for persistent prompt cache; version-probe before enabling. Research: .tmp/research/persistent-kv-cache-solutions-2026-12-02.md

**Context:**

(fill in before starting: why this change, constraints, alternatives considered.)

**Acceptance Criteria:**

- [ ] Implementation complete
- [ ] Tests passing
- [ ] Documentation updated
