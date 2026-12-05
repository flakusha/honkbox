<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: upscale-hires-model-pass

<!-- markdownlint-disable MD013 MD034 MD037 MD050 -->

**Status:** Not Started
**Priority:** high
**Effort:** Medium
**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

**Summary:**

Wire model-backed hires upscale on the generate path: add upscaler slug to ImagesHiresFix (crates/server/src/routes/api/images.rs:182-194), resolve server-side to a weight file, add Option`<PathBuf>` on Txt2ImgRequest/HiresFix (crates/sd-core/src/lib.rs:391-393), pass through wire_model via hires_params(SD_HIRES_UPSCALER_MODEL, params, Some(path)) instead of None (lib.rs:840-843,878-879), record esrgan:`<file>` in HiresRecord sidecar (crates/server/src/jobs.rs:258-261, recorded routes/images_generate.rs:1066). Add catalog rows for RealESRGAN_x4plus and RealESRGAN_x4plus_anime_6B .pth with BSD-3-Clause attribution. Ground: upscale-models-2026-12-04.md sections 4-5, upscale-claim-check-2026-12-04.md sections 1,3. Caveats: TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability.

**Context:**

(fill in before starting: why this change, constraints, alternatives considered.)

**Acceptance Criteria:**

- [ ] Implementation complete
- [ ] Tests passing
- [ ] Documentation updated
