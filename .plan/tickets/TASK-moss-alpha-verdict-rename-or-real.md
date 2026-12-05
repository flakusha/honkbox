<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: MOSS alpha verdict: rename-or-real

<!-- markdownlint-disable MD013 MD034 MD037 MD050 -->

**Status:** Not Started
**Priority:** medium
**Effort:** Medium
**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

**Summary:**

Decide padded vs real alpha for MOSS: crates/ash-backend/src/sd.rs:417 writes out[i*4+3]=255 unconditionally and moss_pipeline/tests.rs:188 asserts only buffer shape/determinism, while FLUX2_SMALL pins 3-channel RGB (vae_family.rs:469-478) decoded via moss_vae.rs:30-37. Either rename claim to deterministic RGB-in-RGBA8 or specify a real alpha source with reference citation. Per ash-qkm-gaps-stage2-2026-12-04.md §3. Blocks honest VAE-slice closure. Caveats: TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability.

**Context:**

(fill in before starting: why this change, constraints, alternatives considered.)

**Acceptance Criteria:**

- [ ] Implementation complete
- [ ] Tests passing
- [ ] Documentation updated
