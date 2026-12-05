<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: kandinsky-external-routing

<!-- markdownlint-disable MD013 MD034 MD037 MD050 -->

**Status:** Not Started
**Priority:** low
**Effort:** Medium
**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

**Summary:**

Add Kandinsky external-only routing: CatalogEntry (crates/api-types/src/api/catalog.rs:41-63) carries id/repo/file/kind/quant/license/verified_date/notes/local with no execution-routing field; existing external_only lives in the 3D-format domain only (server/src/formats/registry.rs:69, kind.rs:118-119, never read in-process). Add catalog row field (execution local-only|external-only) plus the orchestration routing rule honoring it; Kandinsky rows flagged external-ComfyUI-only, no local wiring. Ground: upscale-video-seam-answers-2026-12-04.md U11, seedvr-kandinsky-upscale-2026-12-04.md sections 5-6. Caveats: TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability.

**Context:**

(fill in before starting: why this change, constraints, alternatives considered.)

**Acceptance Criteria:**

- [ ] Implementation complete
- [ ] Tests passing
- [ ] Documentation updated
