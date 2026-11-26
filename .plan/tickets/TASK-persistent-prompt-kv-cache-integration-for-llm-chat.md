<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: Persistent prompt/KV cache integration for LLM chat

**Status:** Not Started
**Priority:** high
**Effort:** Medium
**Epic:** epic-persistent-inference-cache
**Tags:** llm, cache
**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

**Summary:**

Integrate content-keyed persistent prompt/KV cache into honkbox LLM path. Reuse persistent cache store; miss on unknown identity; atomic writes; GC; no GPU on hit. Research: .tmp/research/persistent-kv-cache-solutions-2026-12-02.md

**Context:**

(fill in before starting: why this change, constraints, alternatives considered.)

**Acceptance Criteria:**

- [ ] Implementation complete
- [ ] Tests passing
- [ ] Documentation updated
