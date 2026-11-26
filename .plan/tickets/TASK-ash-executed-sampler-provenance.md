# TASK: Record the executed Ash sampler, not the requested name

**Status:** Done
**Priority:** high
**Effort:** Small
**Epic:** epic-sd-native-backend
**Tags:** ash, sampler, provenance, honesty
**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability


**Work landed (2026-11-29, operator choice: additive sidecar field):** `SdPipeline::executed_kernel()` defaults to `None`; Ash reports `ash-sd:ddim-discrete`; `BundleInputs.executed_kernel` reaches `final_00.json` and the canonical determinism key. The requested sampler name stays in `sampler`. The canonical-row/refusal criteria remain open.
**Summary:**

Make the Ash SD1.5 default row the single source of recipe truth and record the sampler kernel that actually ran in the bundle sidecar.

**Context:**

`sampler_defaults.rs:24-29` names the SD1.5 row `euler`/discrete while its own module comment calls that the DDIM/discrete path; `sd.rs:415` always builds `DdimSampler`. `routes/images_recipe.rs:84-90` names the same recipe `EulerA`/discrete/CFG 7.0. A request with `recipe:"sd15"` is refused by `validate` while the default path is admitted and labelled `euler` for a DDIM render. The three sources cannot all be true; the sidecar must describe the executed kernel regardless of which name wins.

**Acceptance Criteria:**

- One canonical SD1.5 recipe row is referenced by `images_recipe.rs` and `sampler_defaults.rs`; no second literal default.
- `AshSdPipeline::generate` returns the executed kernel name; the image sidecar stores that value, not the requested or defaulted name.
- An unimplemented sampler/scheduler name is refused with the missing kernel named; no unsupported name is silently replaced by the default.
- `recipe:"sd15"` resolves through the shared row and is no longer refused by an internal disagreement.

**Verification:**

- `cargo test --locked -p honkbox-ash-backend sampler_defaults`
- `cargo test --locked -p honkbox-server images_generate`

**Links:**

- `.tmp/research/sd-modern-inference-next-cuts-2026-11-29.md` §3 S0
- `crates/ash-backend/src/sampler_defaults.rs`, `crates/ash-backend/src/sd.rs`
- `crates/server/src/routes/images_recipe.rs`

**Non-goals:**

- No new sampler or scheduler kernel, no sigma grid, no wire default flip before the dispatch ticket lands, no cross-backend byte-equality claim.

git issue: 751b08c

**Resolved:** 2026-11-29 registry-driven close: git issue 751b08c (registry tip: e14ac86 Konstantin Fedotov Close issue)
