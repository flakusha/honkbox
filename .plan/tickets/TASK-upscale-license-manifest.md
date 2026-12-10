<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: upscale-license-manifest

<!-- markdownlint-disable MD013 MD034 MD037 MD050 -->

**Status:** In Progress
**Priority:** low
**Effort:** Medium
**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

**Summary:**

Add upscaler license manifest rows: license records key on (kind, file name) via record_for_entry/record_for_slug (crates/server/src/licenses.rs:88-128, kind_name 62-82); each new weight row needs a manifest license entry with BSD-3-Clause attribution for RealESRGAN_x4plus and anime_6B, else weights serve local-only-with-warning. Ground: upscale-models-2026-12-04.md sections 4-5, upscale-claim-check-2026-12-04.md sections 1,3 seam 3. Caveats: TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability.

**Context:**

(fill in before starting: why this change, constraints, alternatives considered.)

**Acceptance Criteria:**

- [ ] Implementation complete
- [ ] Tests passing
- [ ] Documentation updated

## Outcome (partial, 2026-12-10)

On branch feat/upscale-hires-r8r9-2026-12-10 (R8 commit 6072945dc, pending finalize): the two ESRGAN rows landed in crates/server/src/catalog.json (kind upscaler, BSD-3-Clause plus attribution, sha256 honest-null) — per the R8/R9 design these rows are the manifest entries the license lookup keys on. Left In Progress, not Done: the remaining gate-wiring verification for the license lookup stays with this satellite and was not separately proven in the R8 lane.

## Outcome (2026-12-11, still In Progress — execution env-blocked)

Lane upscale-licensemanifest-2026-12-11: SKIP check failed (lookup reachable but unpinned, upscaler slug never gated), so wired + tested: resolved upscaler slug now rides license_gate::gate in routes/images_generate.rs (same refusal mapping as the base-model gate; unlisted local files fall back to the never-refused local-only record; enforce=false no-op); catalog/tests.rs gains upscaler_license_rows_key_on_landed_manifest (both ESRGAN rows resolve BSD-3-Clause + attribution, unlisted file is None). cargo fmt --check 0 on touched files. Scoped cargo test + clippy BLOCKED by pre-existing registry breakage (bindgen-0.73.2 vs syn-2.0.119/3.0.10 via whisper-rs-sys build.rs; no dep changes in diff) — rerun owed on a healthy registry. Evidence .tmp/intercom/FIXED-upscale-licensemanifest-2026-12-11.md.
