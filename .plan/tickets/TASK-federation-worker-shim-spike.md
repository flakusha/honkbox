<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: federation-worker-shim-spike

<!-- markdownlint-disable MD013 -->

**Status:** Not Started
**Priority:** low
**Effort:** Small
**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

**Summary:**

Grounded in `.tmp/research/federated-llm-apps-protocols-2026-12-05.md` (§1 AI Horde L6-17, Honkbox join path: out-of-process worker shim) and `.tmp/research/federated-sd-image-apps-protocols-2026-12-05.md` (§1 AI Horde L10-20, §2c ComfyUI remote substrate L44-47, §SD-specific constraints L70-77). Fit: `.tmp/research/federated-inference-honkbox-fit-2026-12-05.md` (§Concrete integration shapes #1 L37 sidecar boundary; local-first/admission authoritative).

Spike one out-of-process federation shim that keeps honkbox core unchanged: preferred candidate AI Horde worker shim (LLM or SD) that pops jobs from Horde and forwards to local honkbox `/v1/chat/completions` or `/v1/images/generations`, then submits result. Alternative recorded: ComfyUI remote-substrate adapter against plain `/prompt`+ws. No new deps in core; shim lives outside core (script/sidecar) and uses existing HTTP API only.

Deliverable: short design note + runnable proof script with fake/local endpoint, documenting protocol mapping, auth (API key/kudos or none), model-name mapping, payload/size limits, async poll/submit semantics, and content-policy obligations (NSFW/CSAM for public pools).

Caveats:

- TOCTOU: job claim/submit windows are racy; use Horde job id/submit semantics idempotently.
- Security: shim exposes local capability to external queue; bind/local auth required; never leak secrets upstream.
- Authorization: explicit operator opt-in; API key stored as secret, not logged.
- Parallelism: one in-flight job per shim worker unless bounded; respect local admission.
- Lock/unlock lifecycle: shim must cancel/abandon cleanly; no orphan local job after upstream cancel.
- Partial failure: submit failure after local success needs retry with idempotent job id; record outcome.
- Rollback: stop shim process; no core state/schema change.
- Stale state: model/capability advertisement can drift from actual local models.
- Data races: avoid shared mutable state between poll/submit threads; single-owner loop preferred.
- Idempotency: dedupe by remote job id; safe resubmit/retry.
- Observability: log job id/model/outcome/latency only; no prompt/image payload logging.

**Context:**

(fill in before starting: why this change, constraints, alternatives considered.)

**Acceptance Criteria:**

- [ ] Implementation complete
- [ ] Tests passing
- [ ] Documentation updated
