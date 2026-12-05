<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: Qwen VAE-decode wiring via shared adapter

<!-- markdownlint-disable MD013 MD034 MD037 MD050 -->

**Status:** Not Started
**Priority:** high
**Effort:** Medium
**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

**Summary:**

Wire Qwen-Image 2.1 VAE decode from the existing QWEN_IMAGE21 spec (vae_family.rs:488-505, spec_by_name qwen-image21 at :512) through the shared decode_cpu adapter, mirroring moss_vae.rs:1-37 shape (contract plus geometry plus decode plus no-weights disclaimer). Cite the code channel form (latent 64, no pack, RGBA 16x) not the research 16ch-f8 form; scale/shift 1.0/0.0 at :499-500 are unpinned placeholders until a reference decode runs. Per ash-qkm-gaps-stage2-2026-12-04.md §0.4 and §1.3. Caveats: TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability.

**Context:**

(fill in before starting: why this change, constraints, alternatives considered.)

**Acceptance Criteria:**

- [ ] Implementation complete
- [ ] Tests passing
- [ ] Documentation updated
