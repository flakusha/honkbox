<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: Ash Anima LoRA parity test (mapper diff + epsilon/pixel vs sd-core)

<!-- markdownlint-disable MD013 MD034 MD037 MD050 -->

**Status:** Not Started
**Priority:** high
**Effort:** Medium
**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

**Summary:**

Unit (no GPU): feed every key of the real edit-LoRA header through the ash key-mapper; assert zero unmatched LoRA keys AND zero mapper outputs naming a tensor absent from the base header; run the same header through sd.cpp convert_tensor_name and diff the two mappings key-for-key (per ash-anima-lora-header-2026-12-04.md §5). Behavioral: same base + same edit LoRA + same strength on the sd.cpp path (LoraRef path/strength, sd-core/src/lib.rs:301-307) vs ash once G1/G4 land; compare first-step epsilon then final pixels; stacking order per src/model_manager.cpp:643-733. Trigger words have no field yet (Txt2ImgRequest/LoraRef carry path+strength only) — out of scope, separate G6 item. Caveats: TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability.

**Context:**

(fill in before starting: why this change, constraints, alternatives considered.)

**Acceptance Criteria:**

- [ ] Implementation complete
- [ ] Tests passing
- [ ] Documentation updated
