<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: upscale-hf-token-knob

<!-- markdownlint-disable MD013 MD034 MD037 MD050 -->

**Status:** Not Started
**Priority:** low
**Effort:** Medium
**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

**Summary:**

Add outbound HF token knob for gated weight repos: send_get does bare client.get with no Authorization ever attached (downloads/resume.rs:147-158); URL is the public resolve endpoint (downloads/manager.rs:154, bases downloads/state.rs:26-28); no HF_TOKEN/bearer knob in the download stack (inbound Bearer hits are API-key middleware only). Gated repos (ByteDance-Seed, kopper) 401/403 into generic Outcome::failed. Add env Bearer knob scoped to huggingface.co, or document scoped manual-drop plus expected_sha verification (manager.rs:178-183 resolves published checksums). Ground: upscale-video-seam-answers-2026-12-04.md U8-knob, seedvr-kandinsky-upscale-2026-12-04.md sections 5-6. Caveats: TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability.

**Context:**

(fill in before starting: why this change, constraints, alternatives considered.)

**Acceptance Criteria:**

- [ ] Implementation complete
- [ ] Tests passing
- [ ] Documentation updated
