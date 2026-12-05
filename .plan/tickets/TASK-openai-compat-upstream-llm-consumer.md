<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: openai-compat-upstream-llm-consumer

<!-- markdownlint-disable MD013 -->

**Status:** Not Started
**Priority:** medium
**Effort:** Medium
**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

**Summary:**

Grounded in `.tmp/research/federated-inference-honkbox-fit-2026-12-05.md` (Current consumer/upstream surfaces L16-23; Gap matrix L28-34 B: routing/failover/model mapping partial; Concrete integration shapes #2 L38; Risks L43-48) and `.tmp/research/federated-inference-landscape-2026-12-05.md` (§7 LiteLLM/router contrast L65-68, §Risks L83-88). Also `.tmp/research/federated-llm-apps-protocols-2026-12-05.md` (§2 OpenRouter, §3 LiteLLM consume-as-upstream).

Add a consumer-side OpenAI-compatible remote LLM path behind existing trait seam (`LlmPipeline`), reusing mesh proxy/header rules (`mesh/proxy.rs`, `mesh.rs`: allowlisted headers, regen x-request-id, strip creds, no redirects, timeouts/byte cap). Config-driven upstream + explicit model alias/binding (slug→remote model id); no implicit fallback. Local admission/residency budget is acquired before remote call so federation cannot bypass queue/VRAM/resource accounting. Chat-completions first; embeddings/images/audio out of scope.

Caveats:

- TOCTOU: capability/model availability can change between selection and request; fail with explicit upstream error, no silent reroute.
- Security: prompt/data leaves node; only configured bearer attached; never forward inbound credentials/x-honkbox-* (proxy rules).
- Authorization: only operator-configured upstreams; reject origin escape/non-path targets.
- Parallelism: concurrent requests share upstream; local admission bounds local concurrency/queue.
- Lock/unlock lifecycle: admission lease acquired/released RAII; release on all error paths/stream abort.
- Partial failure: upstream timeout/5xx/oversized stream returns mapped error; no partial success state.
- Rollback: config-gated adapter; disable by config to revert.
- Stale state: model mapping is static config; no auto-discovery merge in this ticket.
- Data races: no shared mutable routing state beyond existing cooldown/admission structures.
- Idempotency: retries/fallbacks are explicit; no duplicate implicit dispatch.
- Observability: record upstream name, model mapping, latency, outcome class; no prompt/body logging.

**Context:**

(fill in before starting: why this change, constraints, alternatives considered.)

**Acceptance Criteria:**

- [ ] Implementation complete
- [ ] Tests passing
- [ ] Documentation updated
