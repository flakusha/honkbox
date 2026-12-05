<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: Krea2 VAE bind on moss_vae pattern

<!-- markdownlint-disable MD013 MD034 MD037 MD050 -->

**Status:** Not Started
**Priority:** high
**Effort:** Medium
**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

**Summary:**

Add new krea_vae.rs mirroring moss_vae.rs:1-37 (contract plus geometry plus decode plus no-weights disclaimer) against the QWEN_IMAGE21 family spec (vae_family.rs:489); no krea_vae.rs exists today and MOSS binding is the template, not the reuse target (different family spec). Per ash-qkm-gaps-stage2-2026-12-04.md §2.2. Lands with its own test; invents no weights. Caveats: TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability.

**Context:**

(fill in before starting: why this change, constraints, alternatives considered.)

**Acceptance Criteria:**

- [ ] Implementation complete
- [ ] Tests passing
- [ ] Documentation updated
