# TASK: Host Ash sigma grids (dispatch follow-up open)

**Status:** in progress
Reopened 2026-12-19: No test evidence for byte-identical ddim output.
**Slice:** Work in progress (2026-11-29, `feat/ash-sampler-dispatch`, issue `7fe0daf`): `sampler_plan.rs` maps the shared SD1.5 row plus request names to DDIM / Euler-a / DPM++ 2M and the sigma grid, `generate` dispatches the landed host steps while `euler` and DDIM stay on the unchanged kernel, and the sidecar kernel is resolved from the request via `SdPipeline::executed_kernel_for`. The canonical SD1.5 row now comes from `honkbox_sd_core::SD15_RECIPE` in both `sampler_defaults.rs` and `images_recipe.rs`.
**Priority:** high
**Effort:** Medium
**Epic:** epic-sd-native-backend
**Tags:** ash, sampler, scheduler, parity
**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability


**Work landed (2026-11-29):** `crates/ash-backend/src/sigma_schedule.rs` supplies discrete/karras/exponential grids with CPU tests. These are the host-side inputs for dispatch; `generate` still constructs `DdimSampler` and does not consume them.
**Summary:**

Ship the host sigma-grid utility for later sampler dispatch; wire `euler_a_step`/`dpmpp_2m_step` into `AshSdPipeline::generate` in a separate slice.

**Context:**

Host step functions exist at `crates/ash-backend/src/sampler.rs:126,192` with CPU equation tests, but no generation caller uses them: `sd.rs:415` always constructs `DdimSampler`. The grid utility now lives in `sigma_schedule.rs`; upstream golden vectors remain owned by `TASK-ash-sigma-tables`. `TASK-ash-diffusion-scheduler-host` is done and explicitly excludes dispatch. Remaining scope here is dispatch only.

**Acceptance Criteria:**

- [x] `Sampler::EulerA` and `Sampler::Dpmpp2m` reach their respective step functions from `AshSdPipeline::generate`; no name is admitted without a callable kernel.
- [x] `get_sigmas(n, sigma_min, sigma_max, t_to_sigma)` covers discrete, karras and exponential with CPU tests; upstream golden-vector parity stays in `TASK-ash-sigma-tables`.
- [ ] `sampler=ddim` output stays byte-identical to the current path (stable seed, stub fixture).
- [x] The executed sampler and scheduler name recorded by the provenance ticket matches the dispatched kernel.

**Verification:**

- `cargo test --locked -p honkbox-ash-backend sampler`
- `cargo test --locked -p honkbox-ash-backend sigma`
- `cargo test --locked -p honkbox-sd-core parity`

**Links:**

- `.tmp/research/sd-modern-inference-next-cuts-2026-11-29.md` §3 S1
- `.tmp/research/sdcpp-upstream-patterns-2026-11-25.md` §2.1
- `TASK-ash-sigma-tables.md`, `TASK-ash-diffusion-scheduler-host.md`
- `crates/ash-backend/src/{sampler.rs,sd.rs}`

**Non-goals:**

- No new model family, no GPU kernel, no approximate step cache, no public default flip before the parity suite passes.

git issue: 7fe0daf

**Resolved:** 2026-11-29 registry-driven close: git issue 7fe0daf (registry tip: f4a1457 Konstantin Fedotov Auto-closed: ticket TASK-ASH-SAMPLER-DISPATCH marked done in index.json)
