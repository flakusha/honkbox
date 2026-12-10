<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: upscale-unknown-slug-errors

<!-- markdownlint-disable MD013 MD034 MD037 MD050 -->

**Status:** Done
**Priority:** medium
**Effort:** Medium
**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

**Summary:**

Add upscaler DTO field plus typed errors: ImagesHiresFix gains upscaler Option`<String>` (crates/server/src/routes/api/images.rs:175-194), resolved server-side copying the images_controlnet.rs:164-166 resolve plus 400 idiom and :221 stub-501 idiom: unknown_upscaler 400 and upscaler stub 501. Ground: upscale-models-2026-12-04.md sections 4-5, upscale-claim-check-2026-12-04.md sections 1,3 seam 8. Caveats: TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability.

**Context:**

(fill in before starting: why this change, constraints, alternatives considered.)

**Acceptance Criteria:**

- [x] Implementation complete
- [x] Tests passing
- [x] Documentation updated

## Outcome

Implemented 2026-12-10 on branch feat/upscale-hires-r8r9-2026-12-10 (pending finalize; R8 commit SHA recorded in the follow-up docs commit on the same branch): ImagesHiresFix.upscaler DTO field; server resolve_upscaler mirroring resolve_controlnet — unknown or wrong-kind slug answers 400 unknown_upscaler, a modeled slug on a non-sd-cpp backend answers 501 upscaler_unsupported; resolution kept outside the pure validate_hires_fix (validator_properties mirror untouched). Covered by hires_upscaler_slug_unknown_400_and_stub_501 in crates/server/tests/images.rs with a fake Upscaler entry and temp weight file.
