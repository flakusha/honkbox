# TASK: Fix ash-related catalog license drift

Status: in-progress
Priority: low
Effort: Small
Owner: p3-infra-contracts lane
**Epic:** epic-docs-tooling
**Tags:** ash, licensing, catalog
**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

**Summary:**

Correct stale catalog license data and add the missing `ash` NOTICE row through the license owner.

**Context:**

The licensing note records a 404 SDXL `license_url`, FLUX.1-schnell `gated` drift and an `ash` NOTICE gap. These are data fixes, not a change of license policy.

**Acceptance Criteria:**

- SDXL `license_url` points to a live `LICENSE.md`.
- FLUX.1-schnell gated status is verified against the catalog row.
- The `ash` NOTICE row is added by the license owner.

**Verification:**

- `bun run spdx`, catalog data tests and license-owner sign-off for the NOTICE row.

**Links:**

- `.tmp/research/ash-next-wave-promotion-candidates-2026-11-24.md` (candidate 7)
- `ash-vulkan-backend-licensing-extensibility-2026-11-24.md` §3-§5

**Non-goals:**

- No license-policy rewrite, model redistribution or vendored GPL code.


git issue: d1930e2
## Outcome

written, UNVERIFIED (no build/test by operator order 2026-12-05). No cargo ran, so `cargo about generate` was not re-run; `bun run spdx` was not run. `Status` is `in-progress`; the criteria above stay open until the finalization commands below pass.

### Data fixes (through the license-owner path; `vendor/` untouched)

- SDXL `license_url` now points at a live `LICENSE.md`: `https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/blob/main/LICENSE.md` (the old `.../blob/main/LICENSE` has no such file). Verified live 2026-12-05: the page renders the OpenRail++-M terms. No license-id change, so `about.hbs` and its generated curated-ids block are unaffected.
- FLUX.1-schnell `gated` is now `true`: the HF API reports `Access: Gated`, `License: apache-2.0` (verified 2026-12-05). License id and URL stay `apache-2.0` / SPDX (Apache-2.0 permits commercial use; only the click-through bit was wrong), and the row notes now record the gating. Consequence, stated plainly: with `enforce = true` the gate now refuses this slug as `model_license_gated` until an HF token flow exists (`license_gate.rs` already refuses gated rows this way; no gate code changed).
- The missing `ash` NOTICE row is added by hand in `cargo about` format: `- ash 0.38.0+1.3.281 (MIT OR Apache-2.0) https://github.com/MaikKlein/ash` with the upstream MIT text (HTML-escaped as the generator does), placed as its own `MIT License (MIT)` section because the `Copyright (c) 2016 ASH` text matches no existing section. It mirrors the neighboring dual-license rows (`sha2`, `hashbrown`), which are also attributed once under MIT.
- `deny.toml` needed no change: `Apache-2.0` and `MIT` are both in the allowlist, so `ash` was already policy-clean; the gap was NOTICE attribution only. `REUSE.toml` needed no change: `ash` is an external crates.io dep, not a vendored or in-tree file.
- `verified_date` stays `2026-11` on both touched rows: `catalog/tests.rs::manifest_is_valid_and_bounded` pins every row to that string, so a bump would fail the suite. Re-verification dates live in the row notes instead.

### Link correction

`.tmp/research/ash-next-wave-promotion-candidates-2026-11-24.md` (candidate 7) is not present in the checkout; no claim from it is used here. The licensing facts above come from live upstream pages plus `ash-vulkan-backend-licensing-extensibility-2026-11-24.md` §2 (ash: Apache-2.0 OR MIT, keep-notice rule).

### Tests written, not run

None added: the existing gates already cover the touched surfaces — `capabilities_license.rs::shipped_license_ids_are_documented_and_capabilities_expose_the_block` pins every catalog license id in `about.hbs` + NOTICE (ids unchanged), `manifest_is_valid_and_bounded` pins shape/dates, and `licenses.rs` fixtures pin `gated`-refusal behavior at the unit level. A new test asserting `gated == true` on one curated row would pin a remote fact that can legitimately flip back; the row is the record, the tests are the shape.

### Known risks

1. Nothing was compiled or run.
2. The exact `cargo about` rendering (license-text grouping, section order, `(MIT OR Apache-2.0)` vs upstream `MIT/Apache-2.0` spelling) is owed to regeneration: `cargo about generate about.hbs -o NOTICE`.
3. The schnell `gated: true` flip changes enforced-gate behavior for that slug; unenforced deployments only report it.

### Finalization, in order

`cargo about generate about.hbs -o NOTICE` then diff the hand-added `ash` section against the generated one; `bun run spdx`; `cargo test --locked -p honkbox-server --test capabilities_license`; `cargo test --locked -p honkbox-server --test licenses`; `cargo test --locked -p honkbox-server catalog`; `cargo test --locked -p honkbox-server --test downloads catalog_route_merges_snapshot_and_budget`; `cargo clippy --workspace --all-targets -- -D warnings`.
