<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: Ash Anima real-header fetch (base resume + edit LoRA + offline dump)

<!-- markdownlint-disable MD013 MD034 MD037 MD050 -->

**Status:** Not Started
**Priority:** medium
**Effort:** Medium
**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

**Summary:**

Resume huggingface-cli download circlestone-labs/Anima-Base-v1.0-Diffusers into the existing partial cache (all blobs 0 bytes + one *.incomplete per ash-anima-lora-header-2026-12-04.md §1); pick ONE Civitai Anima edit LoRA with named training base, Kohya vs Diffusers/PEFT format, and rank/alpha; dump its safetensors header offline (LE uint64 length + JSON, first 16MB) and compare key prefixes both directions, recording __metadata__ alpha/baked_scale per src/model/adapter/lora.hpp:62-85. Closes G5 precondition; §2 steps 1-3 of the research file. Caveats: TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability.

**Context:**

(fill in before starting: why this change, constraints, alternatives considered.)

**Acceptance Criteria:**

- [ ] Implementation complete
- [ ] Tests passing
- [ ] Documentation updated
