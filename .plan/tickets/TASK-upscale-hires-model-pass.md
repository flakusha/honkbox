<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: upscale-hires-model-pass

<!-- markdownlint-disable MD013 MD034 MD037 MD050 -->

**Status:** Done
**Priority:** high
**Effort:** Medium
**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

**Summary:**

Wire model-backed hires upscale on the generate path: add upscaler slug to ImagesHiresFix (crates/server/src/routes/api/images.rs:182-194), resolve server-side to a weight file, add Option`<PathBuf>` on Txt2ImgRequest/HiresFix (crates/sd-core/src/lib.rs:391-393), pass through wire_model via hires_params(SD_HIRES_UPSCALER_MODEL, params, Some(path)) instead of None (lib.rs:840-843,878-879), record esrgan:`<file>` in HiresRecord sidecar (crates/server/src/jobs.rs:258-261, recorded routes/images_generate.rs:1066). Add catalog rows for RealESRGAN_x4plus and RealESRGAN_x4plus_anime_6B .pth with BSD-3-Clause attribution. Ground: upscale-models-2026-12-04.md sections 4-5, upscale-claim-check-2026-12-04.md sections 1,3. Caveats: TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability.

**Context:**

(fill in before starting: why this change, constraints, alternatives considered.)

**Acceptance Criteria:**

- [x] Implementation complete
- [x] Tests passing
- [x] Documentation updated

## Outcome

Implemented 2026-12-10 on branch feat/upscale-hires-r8r9-2026-12-10 (pending finalize; R8 commit SHA recorded in the follow-up docs commit on the same branch): HiresFix.upscaler_model plus modeled/latent hires_vendor_params with a missing-file loud refusal in sd-core (never reaching the vendor MODEL+None panic); ImagesHiresFix.upscaler DTO with codegen regen (gen/api-types.ts + openapi.json via the codegen chain only); server resolve_upscaler threading the resolved path into HiresFix; sidecar esrgan:<file>; two ESRGAN catalog rows (BSD-3-Clause, sha256 honest-null). No real weights anywhere; download-kind satellite deferred untouched.
