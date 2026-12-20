<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: mesh-provider-manifest-readonly

<!-- markdownlint-disable MD013 -->

**Status:** done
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

Inbound federation had no provider surface: `/mesh/v1/models` existed only as
the outbound discovery client path, and inbound mesh had only
`POST /v1/mesh/reroute`. The manifest reuses existing vocabulary instead of a
second contract: model ids/kinds come from the live catalog snapshot, and
admitting routes from the `/v1/capabilities` queue rows (`reserved` means no
route) joined to the existing `ADMITTING_ROUTES` table. Route chosen:
`GET /mesh/v1/models` - the same path the discovery client fetches, so a
honkbox instance is consumable as a peer without a new protocol. No new
dependency, no peer state, no auth surface.

**Acceptance Criteria:**

- [x] Implementation complete - `GET /mesh/v1/models` mounted in
      `models_runtime.rs`, DTOs in `api-types`, behind the existing auth hoops.
- [x] Tests passing - api-types 61 passed; `--test mesh_provider_manifest` 277
      passed; `--bin honkbox metrics` 16 passed; `--test
      metrics_routes_and_import` 699 passed / 2 ignored; `cargo fmt --all --
      --check` EXIT 0. `bun run codegen:check` fails only the pre-commit
      `git diff` drift step (generation covered 101 mounted routes).
- [x] Documentation updated - deployment-shape note in
      `docs/guide/operations.md`; OpenAPI and TS bindings regenerated.

## Verification (2026-12-20, `tree/lane-wave16-2026-12-20`)

All cargo commands with `CARGO_TARGET_DIR=/tmp/honkbox/cargo` and `--locked`:

| Command | Result |
| --- | --- |
| `cargo fmt --all -- --check` | EXIT 0 |
| `cargo test -p honkbox-api-types` | EXIT 0 - 61 passed, 0 failed |
| `cargo test -p honkbox-server --test mesh_provider_manifest` | EXIT 0 - 277 passed, 0 failed |
| `cargo test -p honkbox-server --bin honkbox metrics` | EXIT 0 - 16 passed, 794 filtered out |
| `cargo test -p honkbox-server --test metrics_routes_and_import` | EXIT 0 - 699 passed, 2 ignored |
| `bun run codegen:check` | EXIT 1 - only the final `git diff --exit-code -- packages/web-ui/src/gen/` drift step (uncommitted lane); generation steps passed: api-types 61, openapi covers all 101 mounted routes, ash shaders 29/29, dprint OK |

Full evidence: `.tmp/intercom/LANE-mesh-manifest-2026-12-20.md`.

Unproven: no HTTP-level request against the mounted endpoint was made (the
builder is unit-tested; the mount is covered by OpenAPI route coverage and the
metrics parity test).

Post-commit verification (2026-12-20): after commit `d5712cfc`,
`bun run codegen:check` is EXIT 0 (101 mounted routes, dprint OK, drift clean),
so the pre-commit EXIT 1 recorded above is superseded.
