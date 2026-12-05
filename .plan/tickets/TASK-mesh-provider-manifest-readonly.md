<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: mesh-provider-manifest-readonly

<!-- markdownlint-disable MD013 -->

**Status:** Not Started
**Priority:** medium
**Effort:** Small
**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

**Summary:**

Grounded in `.tmp/research/federated-inference-honkbox-fit-2026-12-05.md` (Smallest next step L59-60; Current provider surfaces L7-15; Concrete integration shapes #1 L37; Gap matrix L28-34) and `.tmp/research/federated-inference-landscape-2026-12-05.md` (§1 mesh-llm L5-14, §Risks/fit L81-89).

Add read-only provider manifest endpoint (`/mesh/v1/models` or equivalent) derived at request time from existing registry + `/v1/capabilities` (`routes/capabilities.rs`, `registry/src/lib.rs`). Advertises model ids/kinds/admitting routes only; no reservation/scheduling/peer mutation. Admission/residency remains authoritative (`admission.rs`).

Add short deployment note: supported shape is gateway/router fronting honkbox `/v1/*` (operator-managed sidecar handles peer auth/discovery/traffic shaping); honkbox stays local-first single binary. No new deps, no in-process peer scheduling/discovery announce/quota system.

Caveats:

- TOCTOU: manifest is point-in-time advisory snapshot, not reservation (mesh_discovery.rs is observational).
- Security: expose only already-surfaced capability/slug metadata; never leak paths/secrets/tokens.
- Authorization: follows existing auth middleware; no new auth surface.
- Parallelism: read-only handler; no shared mutable state beyond existing reads.
- Lock/unlock lifecycle: none.
- Partial failure: registry/capability read failure returns explicit error; no partial manifest.
- Rollback: endpoint/doc-only change; safe revert.
- Stale state: snapshot may lag load/unload; document observational semantics.
- Data races: none (read-only).
- Idempotency: GET is idempotent.
- Observability: reuse existing request metrics/logging.

**Context:**

(fill in before starting: why this change, constraints, alternatives considered.)

**Acceptance Criteria:**

- [ ] Implementation complete
- [ ] Tests passing
- [ ] Documentation updated
