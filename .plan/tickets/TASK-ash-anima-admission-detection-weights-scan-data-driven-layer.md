<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: Ash Anima admission detection (weights scan, data-driven layer count)

<!-- markdownlint-disable MD013 MD034 MD037 MD050 -->

**Status:** Not Started
**Priority:** high
**Effort:** Medium
**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

**Summary:**

Extend checkpoint_family.rs:9-20 (only Sd15/Sd2/Sdxl/Unknown today) with an Anima marker scanned from weights per anima.hpp:32-58 (detect_from_weights over prefix + .blocks.), full names model.diffusion_model.net.blocks.{i}... per anima.hpp:572-587. Layer count must be data-driven from the scan: AnimaConfig default num_layers=28 (:20-30) matches neither prior research's hardcoded 40 nor any constant in the struct, and v1 vs v2 may differ — confirm against the real header (per ash-anima-lora-header-2026-12-04.md §§3,6). Registry facts for the family row: VERSION_ANIMA, is_dit, VAE kind WAN, video_tae, flow-pred shift 3.0 per src/model/integrations/anima.cpp:22-43. Caveats: TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability.

**Context:**

(fill in before starting: why this change, constraints, alternatives considered.)

**Acceptance Criteria:**

- [ ] Implementation complete
- [ ] Tests passing
- [ ] Documentation updated
