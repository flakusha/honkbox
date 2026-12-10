<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: upscale-license-manifest

<!-- markdownlint-disable MD013 MD034 MD037 MD050 -->

**Status:** Done
**Priority:** low
**Effort:** Medium
**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

**Summary:**

Add upscaler license manifest rows: license records key on (kind, file name) via record_for_entry/record_for_slug (crates/server/src/licenses.rs:88-128, kind_name 62-82); each new weight row needs a manifest license entry with BSD-3-Clause attribution for RealESRGAN_x4plus and anime_6B, else weights serve local-only-with-warning. Ground: upscale-models-2026-12-04.md sections 4-5, upscale-claim-check-2026-12-04.md sections 1,3 seam 3. Caveats: TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability.

**Context:**

(fill in before starting: why this change, constraints, alternatives considered.)

**Acceptance Criteria:**

- [x] Implementation complete
- [x] Tests passing
- [x] Documentation updated

## Outcome (partial, 2026-12-10)

On branch feat/upscale-hires-r8r9-2026-12-10 (R8 commit 6072945dc, pending finalize): the two ESRGAN rows landed in crates/server/src/catalog.json (kind upscaler, BSD-3-Clause plus attribution, sha256 honest-null) — per the R8/R9 design these rows are the manifest entries the license lookup keys on. Left In Progress, not Done: the remaining gate-wiring verification for the license lookup stays with this satellite and was not separately proven in the R8 lane.

## Outcome (2026-12-11, still In Progress — execution env-blocked)

Lane upscale-licensemanifest-2026-12-11: SKIP check failed (lookup reachable but unpinned, upscaler slug never gated), so wired + tested: resolved upscaler slug now rides license_gate::gate in routes/images_generate.rs (same refusal mapping as the base-model gate; unlisted local files fall back to the never-refused local-only record; enforce=false no-op); catalog/tests.rs gains upscaler_license_rows_key_on_landed_manifest (both ESRGAN rows resolve BSD-3-Clause + attribution, unlisted file is None). cargo fmt --check 0 on touched files. Scoped cargo test + clippy BLOCKED by pre-existing registry breakage (bindgen-0.73.2 vs syn-2.0.119/3.0.10 via whisper-rs-sys build.rs; no dep changes in diff) — rerun owed on a healthy registry. Evidence .tmp/intercom/FIXED-upscale-licensemanifest-2026-12-11.md.


## Outcome (2026-12-10, verified — Done)

Verify lane license-manifest-verify2: after bindgen lock fix landed on master, rebased branch fix/upscale-license-manifest-verify-2026-12-10 onto master (metrics EXPECTED_DOWNLOAD_KINDS +"upscaler" commit skipped as duplicate — identical fix already on master, weave-checked at metrics/tests.rs:433). Gate: `CARGO_TARGET_DIR=/tmp/cargo-honkbox cargo test --locked -p honkbox-server --test licenses` EXIT 0, 183 passed / 0 failed — incl. catalog::tests::upscaler_license_rows_key_on_landed_manifest (RealESRGAN_x4plus + RealESRGAN_x4plus_anime_6B resolve BSD-3-Clause + attribution; unlisted file None), shipped_manifest_has_a_license_on_every_row, license_gate refusal/territory/local-only tests, and metrics served_exposition_has_closed_label_vocabularies. Evidence .tmp/intercom/FIXED-license-manifest-verify-2026-12-10.md, log .tmp/lm-gate-verify4.log.
## Outcome (2026-12-11, verified + fixed)

Correction to the note above: the upscaler call site passed the RAW request slug to the license gate, not the resolved slug. Verdict on that UNVERIFIED concern: the alias fail-open was REAL. `resolve_upscaler` (routes/images_generate.rs:262-307) resolves any declared name via `resolve_model_entry` -> `ModelCatalogEntry::matches_name` (id/slug/aliases, api-types models.rs:231-233), but `record_for_slug` matched only id/slug plus manifest id/file-name fallbacks (licenses.rs:112-129). A secondary alias therefore resolved to no record, and the gate fell back to the never-refused local-only record (license_gate.rs:130-141,151), so a gated, territory-restricted or non-commercial upscaler row would not be refused. The base-model gate passes the resolved `entry.slug` (images_recipe.rs:12-16, images_generate.rs:963), which masked the gap there. The first alias or `advertise_as` name is the served `id` and was already safe; later aliases were not.

Fixed at both layers: (1) `resolve_upscaler` now returns the resolved catalog slug and the gate uses it, matching the base-model pattern; (2) `record_for_slug` matches every declared name through `matches_name`, closing the same gap for every other gate that takes a request name (grid, edit, panorama, replay, chat, vae/clip, bundle sidecars).

Tests: crates/server/tests/licenses.rs `secondary_alias_resolves_to_the_curated_record_and_refuses` (gated non-commercial FLUX VAE requested by a secondary alias is refused `model_license_gated`); catalog/tests.rs `upscaler_alias_resolves_the_landed_manifest_row` (ESRGAN alias resolves BSD-3-Clause). Gates: licenses suite 185 passed / 0 failed; catalog upscaler filter 2 passed / 0 failed / 484 filtered; rustfmt --check EXIT 0 on the four touched files; scoped `cargo clippy -p honkbox-server --all-targets -- -D warnings` EXIT 101 with ZERO diagnostics in touched files (six pre-existing findings in untouched crates/server/tests/model_provenance.rs, plus whisper bindings and the unused workspace dep); `bun run deny` EXIT 0 (advisories ok, bans ok, licenses ok). Evidence .tmp/intercom/FIXED-upscale-license-verify-2026-12-11.md.
