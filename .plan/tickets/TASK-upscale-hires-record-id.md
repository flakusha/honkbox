<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: upscale-hires-record-id

<!-- markdownlint-disable MD013 MD034 MD037 MD050 -->

**Status:** Done
**Priority:** medium
**Effort:** Medium
**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

**Summary:**

Decide HiresRecord upscaler id typing: HiresRecord.upscaler is &'static str (crates/server/src/jobs.rs:258-261) while sidecar must record esrgan:`<file>` vs latent; batch bundles share one dir (routes/images_generate.rs:315-328). Decide interned-id scheme before adding video entries. Ground: upscale-models-2026-12-04.md sections 4-5, upscale-claim-check-2026-12-04.md sections 1,3 seam 6. Caveats: TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability.

**Context:**

(fill in before starting: why this change, constraints, alternatives considered.)

**Acceptance Criteria:**

- [x] Implementation complete
- [x] Tests passing
- [x] Documentation updated

## Outcome

Implemented 2026-12-10 on branch feat/upscale-hires-r8r9-2026-12-10 (pending finalize; R8 commit SHA recorded in the follow-up docs commit on the same branch): HiresRecord.upscaler changed from a static string slice to String, holding latent or esrgan:<file>; all constructors updated (jobs tests, image_metadata tests, determinism test, generate route sidecar). Latent sparse JSON value unchanged, so existing sidecar assertions hold.
